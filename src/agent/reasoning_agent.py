"""
Reasoning Agent - Autonomous ticket classification with ReAct loop.

This agent uses a Reasoning + Acting (ReAct) pattern to:
1. Observe the current state
2. Think about what to do next
3. Take an action (use a tool)
4. Evaluate the result
5. Repeat until done
"""

import json
import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger

from src.llm_providers.base import LLMProvider
from src.agent.tools import ToolRegistry, ToolResult, create_classification_tools, _validate_classification
from src.agent.memory import AgentMemory, ClassificationRun
from src.agent.classifier import ClassificationResult, Theme
from src.utils.data_loader import Ticket


# ReAct Prompt Template
REACT_SYSTEM_PROMPT = """You are an autonomous ticket classification agent. You analyze support tickets and classify them into meaningful themes.

You operate in a loop: THINK → ACT → OBSERVE → THINK → ...

You have access to these tools:
{tools}

## Response Format

Always respond in this exact format:

THOUGHT: <your reasoning about the current situation and what to do next>
ACTION: <tool_name>
ACTION_INPUT: <JSON input for the tool>

OR if you're done:

THOUGHT: <final reasoning>
FINAL_ANSWER: <your final classification result as JSON>

## REQUIRED WORKFLOW:

1. **FIRST**: Run `classify` to categorize the tickets
2. **THEN**: Run `validate` to check classification quality
3. **CHECK FOR ISSUES**:
   - If many tickets are in "Other" categories → RE-CLASSIFY (this is a problem!)
   - If a theme has >30% of tickets → needs splitting
   - If quality < 80% → needs refinement
4. **REFINE** if any issues found, then validate again
5. **FINALLY**: Return FINAL_ANSWER only when:
   - Less than 15% tickets in "Other" themes
   - No single theme has >30% of tickets
   - Quality score >= 80%

CRITICAL: Having many tickets in "Other" means classification failed. You MUST refine until "Other" is minimized.

Be methodical. Don't accept poor results."""


REACT_USER_PROMPT = """## Current Task
Classify the following {ticket_count} tickets into meaningful themes.

## Tickets
{tickets_summary}

## Memory Context
- Past runs: {past_runs_count}
- Learned themes: {learned_themes_count}
- Effective themes: {effective_themes}

## Current State
{current_state}

What is your next step?"""


@dataclass
class AgentStep:
    """A single step in the agent's reasoning."""
    thought: str
    action: Optional[str] = None
    action_input: Optional[Dict] = None
    observation: Optional[str] = None
    is_final: bool = False
    final_answer: Optional[Dict] = None


@dataclass
class AgentTrace:
    """Complete trace of agent's reasoning."""
    steps: List[AgentStep] = field(default_factory=list)
    final_result: Optional[Dict] = None
    total_steps: int = 0
    success: bool = False
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "steps": [
                {
                    "thought": s.thought,
                    "action": s.action,
                    "action_input": s.action_input,
                    "observation": s.observation,
                    "is_final": s.is_final,
                }
                for s in self.steps
            ],
            "final_result": self.final_result,
            "total_steps": self.total_steps,
            "success": self.success,
            "error": self.error,
        }


class ReasoningAgent:
    """
    Autonomous classification agent using ReAct pattern.
    
    The agent reasons about what to do, takes actions using tools,
    observes results, and iterates until satisfied with the classification.
    """
    
    MAX_STEPS = 10  # Prevent infinite loops
    
    def __init__(
        self,
        provider: LLMProvider,
        classifier,
        memory: Optional[AgentMemory] = None,
        verbose: bool = True,
    ):
        """
        Initialize the reasoning agent.
        
        Args:
            provider: LLM provider for reasoning
            classifier: Underlying classifier to use
            memory: Agent memory (creates new if not provided)
            verbose: Print reasoning steps
        """
        self.provider = provider
        self.classifier = classifier
        self.memory = memory or AgentMemory()
        self.verbose = verbose
        
        # Create tool registry
        self.tools = create_classification_tools(classifier, self.memory)
        
        # State
        self.current_classification = None
        self.trace = AgentTrace()
    
    def run(self, tickets: List[Ticket]) -> Tuple[ClassificationResult, AgentTrace]:
        """
        Run the agent on a list of tickets.
        
        Uses a structured workflow:
        1. Always classify first
        2. Always validate
        3. Refine if needed (up to 3 times)
        4. Return best result
        
        Args:
            tickets: Tickets to classify
            
        Returns:
            Tuple of (ClassificationResult, AgentTrace)
        """
        logger.info(f"🤖 Agent starting classification of {len(tickets)} tickets")
        
        self.trace = AgentTrace()
        self.current_classification = None
        
        # STEP 1: Always classify first
        step_count = 0
        step_count += 1
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Step {step_count}: CLASSIFY")
            print(f"{'='*60}")
            print("💭 Classifying tickets...")
        
        classify_result = self.tools.execute("classify", tickets=tickets, use_existing_themes=False)
        if classify_result.success:
            self.current_classification = classify_result.data
            if self.verbose:
                themes = self.current_classification.get("themes", [])
                print(f"   ✓ Created {len(themes)} themes")
        else:
            logger.error(f"Classification failed: {classify_result.message}")
            self.trace.error = classify_result.message
            return None, self.trace
        
        # Record step
        self.trace.steps.append(AgentStep(
            thought="Classifying tickets into themes",
            action="classify",
            observation=f"Created {len(self.current_classification.get('themes', []))} themes",
        ))
        
        # STEP 2: Always validate
        max_refinements = 3
        for refinement_round in range(max_refinements):
            step_count += 1
            
            if self.verbose:
                print(f"\n{'='*60}")
                print(f"Step {step_count}: VALIDATE (round {refinement_round + 1})")
                print(f"{'='*60}")
            
            validation = _validate_classification(self.current_classification)
            
            if self.verbose:
                print(f"💭 Checking classification quality...")
                if validation.get("issues"):
                    print(f"   ⚠️ Found {len(validation['issues'])} issues:")
                    for issue in validation["issues"]:
                        if issue["type"] == "too_many_in_other":
                            print(f"      - {issue['percentage']}% of tickets in 'Other' themes ({issue['other_ticket_count']} tickets)")
                        elif issue["type"] == "theme_too_broad":
                            print(f"      - Theme '{issue['theme']}' has {issue['percentage']}% of tickets")
                        else:
                            print(f"      - {issue['type']}")
                else:
                    print(f"   ✓ Classification looks good!")
            
            # Record validation step
            self.trace.steps.append(AgentStep(
                thought=f"Validating classification (round {refinement_round + 1})",
                action="validate",
                observation=validation.get("summary", ""),
            ))
            
            # If no issues, we're done
            if not validation.get("needs_refinement"):
                if self.verbose:
                    print(f"\n✅ Validation passed!")
                break
            
            # STEP 3: Refine if needed
            if refinement_round < max_refinements - 1:
                step_count += 1
                
                if self.verbose:
                    print(f"\n{'='*60}")
                    print(f"Step {step_count}: REFINE")
                    print(f"{'='*60}")
                    print(f"💭 Refining classification to fix issues...")
                
                # Re-classify to try to get better results
                classify_result = self.tools.execute("classify", tickets=tickets, use_existing_themes=False)
                if classify_result.success:
                    self.current_classification = classify_result.data
                    if self.verbose:
                        themes = self.current_classification.get("themes", [])
                        print(f"   ✓ Re-classified into {len(themes)} themes")
                
                self.trace.steps.append(AgentStep(
                    thought="Re-classifying to improve quality",
                    action="classify",
                    observation=f"Re-created {len(self.current_classification.get('themes', []))} themes",
                ))
        
        self.trace.total_steps = step_count
        
        self.trace.total_steps = step_count
        self.trace.success = True
        
        # Build final result
        result = self._build_result(tickets)
        
        # Store in memory
        if result:
            self._store_run(result)
        
        logger.info(f"🤖 Agent completed in {step_count} steps")
        
        return result, self.trace
    
    def _format_tickets_summary(self, tickets: List[Ticket]) -> str:
        """Format tickets for prompt (abbreviated)."""
        lines = []
        for t in tickets[:20]:  # Limit for prompt size
            summary = t.summary[:100] + "..." if len(t.summary) > 100 else t.summary
            lines.append(f"- [{t.ticket_id}] {summary}")
        
        if len(tickets) > 20:
            lines.append(f"... and {len(tickets) - 20} more tickets")
        
        return "\n".join(lines)
    
    def _get_current_state(self) -> str:
        """Get current state description."""
        if not self.current_classification:
            return "No classification yet. Need to start classifying."
        
        themes = self.current_classification.get("themes", [])
        quality = self.current_classification.get("quality_score")
        
        state = f"Current classification has {len(themes)} themes"
        if quality:
            state += f", quality score: {quality:.0%}"
        
        return state
    
    def _parse_response(self, response: str) -> AgentStep:
        """Parse agent's response into structured step."""
        thought = ""
        action = None
        action_input = None
        is_final = False
        final_answer = None
        
        # Extract THOUGHT
        thought_match = re.search(r'THOUGHT:\s*(.+?)(?=ACTION:|FINAL_ANSWER:|$)', response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()
        
        # Check for FINAL_ANSWER
        final_match = re.search(r'FINAL_ANSWER:\s*(.+?)$', response, re.DOTALL)
        if final_match:
            is_final = True
            try:
                # Try to parse JSON from final answer
                answer_text = final_match.group(1).strip()
                # Find JSON in the answer
                json_match = re.search(r'\{[\s\S]*\}', answer_text)
                if json_match:
                    final_answer = json.loads(json_match.group())
                else:
                    final_answer = {"raw_answer": answer_text}
            except json.JSONDecodeError:
                final_answer = {"raw_answer": final_match.group(1).strip()}
        else:
            # Extract ACTION
            action_match = re.search(r'ACTION:\s*(\w+)', response)
            if action_match:
                action = action_match.group(1).strip()
            
            # Extract ACTION_INPUT
            input_match = re.search(r'ACTION_INPUT:\s*(.+?)(?=THOUGHT:|ACTION:|$)', response, re.DOTALL)
            if input_match:
                try:
                    input_text = input_match.group(1).strip()
                    # Try to parse as JSON
                    json_match = re.search(r'\{[\s\S]*\}', input_text)
                    if json_match:
                        action_input = json.loads(json_match.group())
                    else:
                        action_input = {"input": input_text}
                except json.JSONDecodeError:
                    action_input = {"input": input_match.group(1).strip()}
        
        return AgentStep(
            thought=thought,
            action=action,
            action_input=action_input,
            is_final=is_final,
            final_answer=final_answer,
        )
    
    def _execute_action(self, action: str, action_input: Dict, tickets: List[Ticket]) -> str:
        """Execute an action and return observation."""
        # Clean up action_input - remove "input" wrapper if LLM added it
        if "input" in action_input and len(action_input) == 1:
            # LLM wrapped everything in "input" key, try to parse
            inner = action_input["input"]
            if isinstance(inner, str):
                try:
                    action_input = json.loads(inner.replace("'", '"'))
                except:
                    action_input = {}
            elif isinstance(inner, dict):
                action_input = inner
            else:
                action_input = {}
        
        # Handle special case for classify action - always inject tickets
        if action == "classify":
            action_input = {"tickets": tickets, "use_existing_themes": action_input.get("use_existing_themes", False)}
        elif action == "validate":
            action_input = {"classification": self.current_classification or {}}
        elif action == "get_stats":
            action_input = {"classification": self.current_classification or {}}
        elif action == "refine":
            action_input = {
                "classification": self.current_classification or {},
                "issues": action_input.get("issues", [])
            }
        elif action == "search_history":
            action_input = {"query": action_input.get("query", "")}
        
        # Execute tool
        result = self.tools.execute(action, **action_input)
        
        # Update state if classification
        if action == "classify" and result.success:
            self.current_classification = result.data
            self.has_validated = False  # Reset validation after new classification
        
        # Track validation
        if action == "validate" and result.success:
            self.has_validated = True
            validation_data = result.data
            if not validation_data.get("needs_refinement", True):
                self.validation_passed = True
        
        # Format observation
        if result.success:
            return json.dumps(result.data, indent=2)[:1000]  # Limit size
        else:
            return f"Error: {result.message}"
    
    def _print_step(self, step_num: int, step: AgentStep):
        """Print step for verbose output."""
        print(f"\n{'='*60}")
        print(f"Step {step_num}")
        print(f"{'='*60}")
        print(f"💭 Thought: {step.thought[:300]}..." if len(step.thought) > 300 else f"💭 Thought: {step.thought}")
        
        if step.is_final:
            print(f"✅ FINAL ANSWER")
        elif step.action:
            print(f"🔧 Action: {step.action}")
            if step.action_input:
                print(f"   Input: {json.dumps(step.action_input)[:200]}")
    
    def _build_result(self, tickets: List[Ticket]) -> Optional[ClassificationResult]:
        """Build ClassificationResult from agent's work."""
        if not self.current_classification:
            return None
        
        themes = []
        for t in self.current_classification.get("themes", []):
            theme = Theme(
                name=t.get("name", "Unknown"),
                description=t.get("description", ""),
                ticket_ids=t.get("ticket_ids", []),
                ticket_count=len(t.get("ticket_ids", [])),
            )
            themes.append(theme)
        
        return ClassificationResult(
            themes=themes,
            total_tickets=len(tickets),
            analysis_notes=f"Agent classification in {self.trace.total_steps} steps",
            provider=self.provider.provider_name,
            model=self.provider.config.model,
            input_ticket_ids=[t.ticket_id for t in tickets],
        )
    
    def _store_run(self, result: ClassificationResult):
        """Store the run in memory."""
        run = ClassificationRun(
            timestamp=datetime.now().isoformat(),
            total_tickets=result.total_tickets,
            theme_count=len(result.themes),
            quality_score=result.quality_report.overall_score if result.quality_report else 0.0,
            themes=[t.to_dict() for t in result.themes],
            model=result.model,
            provider=result.provider,
            notes=f"Agent run in {self.trace.total_steps} steps",
        )
        self.memory.store_run(run)

