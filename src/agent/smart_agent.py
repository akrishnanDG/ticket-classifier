"""
Smart Classification Agent - Autonomous ticket classification with learning.

This agent:
1. Decides optimal clustering parameters based on data
2. Validates results and refines if needed
3. Remembers past runs and learns patterns
4. Detects outliers for human review
5. Uses tools to accomplish tasks
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime
from loguru import logger

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from src.llm_providers.base import LLMProvider
from src.agent.classifier import Theme, ClassificationResult
from src.utils.data_loader import Ticket
from src.metrics.quality_metrics import QualityMetrics
from src.config import get_config, SmartAgentConfig as ConfigSmartAgent


@dataclass
class AgentMemory:
    """Persistent memory for the agent."""
    past_runs: List[Dict] = field(default_factory=list)
    learned_stop_words: List[str] = field(default_factory=list)
    effective_categories: Dict[str, int] = field(default_factory=dict)  # category -> times used
    user_feedback: List[Dict] = field(default_factory=list)
    
    def save(self, path: str = ".smart_agent_memory.json"):
        with open(path, 'w') as f:
            json.dump({
                "past_runs": self.past_runs[-10:],  # Keep last 10
                "learned_stop_words": self.learned_stop_words,
                "effective_categories": self.effective_categories,
                "user_feedback": self.user_feedback[-50:],  # Keep last 50
            }, f, indent=2)
    
    @classmethod
    def load(cls, path: str = ".smart_agent_memory.json") -> "AgentMemory":
        if Path(path).exists():
            with open(path, 'r') as f:
                data = json.load(f)
                return cls(
                    past_runs=data.get("past_runs", []),
                    learned_stop_words=data.get("learned_stop_words", []),
                    effective_categories=data.get("effective_categories", {}),
                    user_feedback=data.get("user_feedback", []),
                )
        return cls()


@dataclass
class ValidationIssue:
    """An issue found during validation."""
    issue_type: str  # cluster_too_large, clusters_similar, outliers, low_coverage
    severity: str  # high, medium, low
    details: Dict[str, Any]
    suggestion: str


@dataclass
class AgentAction:
    """An action taken by the agent."""
    action: str
    params: Dict[str, Any]
    result: Any
    reasoning: str


@dataclass
class SmartAgentConfig:
    """Configuration for the smart classification agent."""
    # Cluster count bounds
    min_clusters: int = 8
    max_clusters: int = 15
    
    # Validation thresholds
    large_cluster_pct: float = 0.20  # Split clusters larger than this
    similar_cluster_threshold: float = 0.80  # Merge clusters more similar than this
    outlier_threshold: float = 0.30  # Flag tickets with similarity below this
    
    # Text processing
    max_words_per_ticket: int = 50
    max_cluster_name_length: int = 30
    high_freq_word_threshold: float = 0.40  # Words appearing in >40% of docs
    
    # Learning
    min_tickets_to_learn: int = 3  # Min tickets in cluster to learn from
    
    # Splitting
    sub_clusters_on_split: int = 3
    
    # Domain-specific configuration (customize for your domain)
    domain_stop_words: List[str] = field(default_factory=list)  # e.g., ['schema', 'registry']
    generic_name_patterns: List[str] = field(default_factory=list)  # e.g., ['schema management']
    
    # Naming prompt customization
    good_name_examples: List[str] = field(default_factory=lambda: [
        "Soft Delete Recovery", "Rate Limit Increases", "API Timeout Errors", "Export to S3 Bucket"
    ])
    bad_name_examples: List[str] = field(default_factory=lambda: [
        "Management", "Issues", "Features", "Updates"
    ])


class SmartClassificationAgent:
    """
    Autonomous classification agent that learns and improves.
    """
    
    # Common stop words (not domain-specific)
    COMMON_STOP_WORDS = [
        'customer', 'ticket', 'request', 'would', 'like', 'want', 'wants',
        'need', 'needs', 'please', 'thanks', 'team', 'support', 'https',
        'com', 'atlassian', 'zendesk', 'slack', 'jira', 'net', 'org',
    ]
    
    def __init__(
        self,
        provider: LLMProvider,
        memory_path: str = ".smart_agent_memory.json",
        verbose: bool = True,
        config: Optional[SmartAgentConfig] = None,
    ):
        self.provider = provider
        self.memory = AgentMemory.load(memory_path)
        self.memory_path = memory_path
        self.verbose = verbose
        
        # Load config: use provided config, or load from app config (config.yaml)
        if config:
            self.config = config
        else:
            app_config = get_config()
            # Convert app config to SmartAgentConfig
            self.config = SmartAgentConfig(
                min_clusters=app_config.smart_agent.min_clusters,
                max_clusters=app_config.smart_agent.max_clusters,
                large_cluster_pct=app_config.smart_agent.large_cluster_pct,
                similar_cluster_threshold=app_config.smart_agent.similar_cluster_threshold,
                outlier_threshold=app_config.smart_agent.outlier_threshold,
                max_words_per_ticket=app_config.smart_agent.max_words_per_ticket,
                max_cluster_name_length=app_config.smart_agent.max_cluster_name_length,
                high_freq_word_threshold=app_config.smart_agent.high_freq_word_threshold,
                min_tickets_to_learn=app_config.smart_agent.min_tickets_to_learn,
                sub_clusters_on_split=app_config.smart_agent.sub_clusters_on_split,
                domain_stop_words=app_config.smart_agent.domain.stop_words,
                generic_name_patterns=app_config.smart_agent.domain.generic_patterns,
                good_name_examples=app_config.smart_agent.domain.good_name_examples,
                bad_name_examples=app_config.smart_agent.domain.bad_name_examples,
            )
        
        self.actions: List[AgentAction] = []
        
        # Will be set during classification
        self.vectorizer = None
        self.embeddings = None
        self.tickets = None
        
        logger.info("Smart Classification Agent initialized")
    
    def classify(self, tickets: List[Ticket]) -> ClassificationResult:
        """
        Main entry point - autonomously classify tickets.
        """
        self.tickets = tickets
        self.actions = []
        
        self._log("🤖 Smart Agent starting classification")
        self._log(f"   Tickets: {len(tickets)}")
        self._log(f"   Memory: {len(self.memory.past_runs)} past runs, {len(self.memory.learned_stop_words)} learned stop words")
        
        # Step 1: Analyze data and decide approach
        self._log("\n📊 Step 1: Analyzing data...")
        analysis = self._analyze_tickets(tickets)
        
        # Step 2: Build TF-IDF with smart stop words
        self._log("\n🔤 Step 2: Building TF-IDF vectors...")
        self._build_vectorizer(tickets)
        
        # Step 3: Decide optimal cluster count
        self._log("\n🎯 Step 3: Finding optimal cluster count...")
        n_clusters = self._decide_cluster_count()
        
        # Step 4: Cluster tickets
        self._log(f"\n📦 Step 4: Clustering into {n_clusters} groups...")
        clusters = self._cluster_tickets(n_clusters)
        
        # Step 5: Validate and refine
        self._log("\n✅ Step 5: Validating results...")
        clusters, issues = self._validate_and_refine(clusters)
        
        # Step 6: Detect outliers
        self._log("\n🔍 Step 6: Detecting outliers...")
        outliers = self._detect_outliers(clusters)
        
        # Step 7: Name clusters
        self._log(f"\n🏷️ Step 7: Naming {len(clusters)} clusters...")
        themes = self._name_clusters(clusters)
        
        # Step 8: Build result
        result = self._build_result(themes, tickets, outliers)
        
        # Step 9: Learn from this run
        self._log("\n🧠 Step 8: Learning from this run...")
        self._learn_from_run(result)
        
        # Summary
        self._log(f"\n{'='*60}")
        self._log(f"✅ Classification complete!")
        self._log(f"   Themes: {len(result.themes)}")
        self._log(f"   Quality: {result.quality_report.overall_score:.0%}")
        self._log(f"   Outliers: {len(outliers)}")
        self._log(f"   Actions taken: {len(self.actions)}")
        
        return result
    
    def _log(self, message: str):
        """Log message if verbose."""
        if self.verbose:
            print(message)
    
    def _record_action(self, action: str, params: Dict, result: Any, reasoning: str):
        """Record an action taken by the agent."""
        self.actions.append(AgentAction(
            action=action,
            params=params,
            result=result,
            reasoning=reasoning,
        ))
    
    def _analyze_tickets(self, tickets: List[Ticket]) -> Dict:
        """Analyze tickets to inform decisions."""
        texts = [self._ticket_to_text(t) for t in tickets]
        
        # Word frequency analysis
        word_counts = Counter()
        doc_counts = Counter()
        
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
            doc_counts.update(set(words))
        
        # Find words that appear in too many documents (candidates for stop words)
        total_docs = len(texts)
        high_freq_words = [
            word for word, count in doc_counts.items()
            if count / total_docs > self.config.high_freq_word_threshold and len(word) > 2
        ]
        
        analysis = {
            "total_tickets": len(tickets),
            "avg_text_length": np.mean([len(t.split()) for t in texts]),
            "high_freq_words": high_freq_words[:20],
            "unique_words": len(word_counts),
        }
        
        self._record_action(
            "analyze_data",
            {"ticket_count": len(tickets)},
            analysis,
            f"Found {len(high_freq_words)} high-frequency words to consider as stop words"
        )
        
        self._log(f"   Avg text length: {analysis['avg_text_length']:.0f} words")
        self._log(f"   High-freq words: {', '.join(high_freq_words[:5])}...")
        
        return analysis
    
    def _build_vectorizer(self, tickets: List[Ticket]):
        """Build TF-IDF vectorizer with smart stop words."""
        # Combine all stop words
        stop_words = list(ENGLISH_STOP_WORDS)
        stop_words.extend(self.COMMON_STOP_WORDS)
        stop_words.extend(self.config.domain_stop_words)
        stop_words.extend(self.memory.learned_stop_words)
        stop_words = list(set(stop_words))
        
        self.vectorizer = TfidfVectorizer(
            max_features=300,
            stop_words=stop_words,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_df=0.5,
        )
        
        texts = [self._ticket_to_text(t) for t in tickets]
        self.embeddings = self.vectorizer.fit_transform(texts).toarray()
        
        # Log top features
        feature_names = self.vectorizer.get_feature_names_out()
        self._log(f"   Features: {len(feature_names)}")
        self._log(f"   Stop words: {len(stop_words)} (including {len(self.memory.learned_stop_words)} learned)")
        
        self._record_action(
            "build_vectorizer",
            {"stop_words_count": len(stop_words)},
            {"features": len(feature_names)},
            f"Built TF-IDF with {len(feature_names)} features"
        )
    
    def _decide_cluster_count(self) -> int:
        """Autonomously decide optimal number of clusters."""
        n_tickets = len(self.tickets)
        
        # Heuristic bounds based on config
        min_k = max(self.config.min_clusters, n_tickets // 15)
        max_k = min(self.config.max_clusters, n_tickets // 5)
        
        # Try different values and pick best silhouette
        best_score = -1
        best_k = min_k
        
        for k in range(min_k, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(self.embeddings)
            score = silhouette_score(self.embeddings, labels)
            
            if score > best_score:
                best_score = score
                best_k = k
        
        self._log(f"   Tested {min_k}-{max_k} clusters")
        self._log(f"   Best: {best_k} clusters (silhouette: {best_score:.3f})")
        
        self._record_action(
            "decide_clusters",
            {"min_k": min_k, "max_k": max_k},
            {"chosen_k": best_k, "silhouette": best_score},
            f"Chose {best_k} clusters based on silhouette score {best_score:.3f}"
        )
        
        return best_k
    
    def _cluster_tickets(self, n_clusters: int) -> Dict[int, List[int]]:
        """Cluster tickets and return cluster -> ticket indices mapping."""
        clustering = AgglomerativeClustering(n_clusters=n_clusters)
        labels = clustering.fit_predict(self.embeddings)
        
        clusters = defaultdict(list)
        for idx, label in enumerate(labels):
            clusters[label].append(idx)
        
        # Sort clusters by size
        cluster_sizes = {k: len(v) for k, v in clusters.items()}
        self._log(f"   Cluster sizes: {sorted(cluster_sizes.values(), reverse=True)[:5]}...")
        
        return dict(clusters)
    
    def _validate_and_refine(self, clusters: Dict[int, List[int]]) -> Tuple[Dict, List[ValidationIssue]]:
        """Validate clusters and refine if needed."""
        issues = []
        total_tickets = len(self.tickets)
        
        # Check for clusters that are too large
        for cluster_id, ticket_indices in list(clusters.items()):
            pct = len(ticket_indices) / total_tickets
            if pct > self.config.large_cluster_pct:
                issues.append(ValidationIssue(
                    issue_type="cluster_too_large",
                    severity="high",
                    details={"cluster_id": cluster_id, "size": len(ticket_indices), "pct": pct},
                    suggestion=f"Split cluster {cluster_id} ({pct:.0%} of tickets)"
                ))
                
                # Auto-split large clusters
                self._log(f"   ⚠️ Cluster {cluster_id} too large ({pct:.0%}), splitting...")
                sub_clusters = self._split_cluster(ticket_indices, n_sub=3)
                
                # Replace original cluster with sub-clusters
                del clusters[cluster_id]
                max_id = max(clusters.keys()) if clusters else -1
                for i, sub in enumerate(sub_clusters):
                    clusters[max_id + 1 + i] = sub
                
                self._record_action(
                    "split_cluster",
                    {"cluster_id": cluster_id, "original_size": len(ticket_indices)},
                    {"new_clusters": len(sub_clusters)},
                    f"Split large cluster into {len(sub_clusters)} smaller ones"
                )
        
        # Check for similar clusters (could be merged)
        cluster_ids = list(clusters.keys())
        for i, c1 in enumerate(cluster_ids):
            for c2 in cluster_ids[i+1:]:
                similarity = self._cluster_similarity(clusters[c1], clusters[c2])
                if similarity > self.config.similar_cluster_threshold:
                    issues.append(ValidationIssue(
                        issue_type="clusters_similar",
                        severity="low",
                        details={"cluster1": c1, "cluster2": c2, "similarity": similarity},
                        suggestion=f"Consider merging clusters {c1} and {c2}"
                    ))
        
        self._log(f"   Issues found: {len(issues)}")
        for issue in issues[:3]:
            self._log(f"   - {issue.issue_type}: {issue.suggestion}")
        
        return clusters, issues
    
    def _split_cluster(self, ticket_indices: List[int], n_sub: Optional[int] = None) -> List[List[int]]:
        """Split a large cluster into smaller sub-clusters."""
        n_sub = n_sub or self.config.sub_clusters_on_split
        if len(ticket_indices) < n_sub * 2:
            return [ticket_indices]
        
        # Get embeddings for this cluster
        cluster_embeddings = self.embeddings[ticket_indices]
        
        # Sub-cluster
        kmeans = KMeans(n_clusters=n_sub, random_state=42, n_init=10)
        sub_labels = kmeans.fit_predict(cluster_embeddings)
        
        sub_clusters = defaultdict(list)
        for i, label in enumerate(sub_labels):
            sub_clusters[label].append(ticket_indices[i])
        
        return list(sub_clusters.values())
    
    def _cluster_similarity(self, indices1: List[int], indices2: List[int]) -> float:
        """Calculate similarity between two clusters."""
        centroid1 = np.mean(self.embeddings[indices1], axis=0)
        centroid2 = np.mean(self.embeddings[indices2], axis=0)
        return cosine_similarity([centroid1], [centroid2])[0][0]
    
    def _detect_outliers(self, clusters: Dict[int, List[int]]) -> List[int]:
        """Detect tickets that don't fit well in their clusters."""
        outliers = []
        
        for cluster_id, ticket_indices in clusters.items():
            if len(ticket_indices) < 3:
                continue
            
            # Calculate centroid
            cluster_embeddings = self.embeddings[ticket_indices]
            centroid = np.mean(cluster_embeddings, axis=0)
            
            # Find tickets far from centroid
            for idx in ticket_indices:
                similarity = cosine_similarity([self.embeddings[idx]], [centroid])[0][0]
                if similarity < self.config.outlier_threshold:
                    outliers.append(idx)
        
        if outliers:
            self._log(f"   Found {len(outliers)} outliers (low similarity to cluster)")
            self._record_action(
                "detect_outliers",
                {},
                {"outlier_count": len(outliers)},
                f"Found {len(outliers)} tickets that don't fit well in their clusters"
            )
        
        return outliers
    
    def _name_clusters(self, clusters: Dict[int, List[int]]) -> List[Theme]:
        """Name each cluster using LLM."""
        themes = []
        
        for cluster_id, ticket_indices in clusters.items():
            # Get sample tickets
            sample_indices = ticket_indices[:5]
            sample_tickets = [self.tickets[i] for i in sample_indices]
            
            # Format for prompt
            tickets_text = "\n".join(
                f"- [{t.ticket_id}] {t.summary}"
                for t in sample_tickets
            )
            
            if len(ticket_indices) > 5:
                tickets_text += f"\n... and {len(ticket_indices) - 5} more similar tickets"
            
            # Build prompt with configurable examples
            good_examples = ', '.join(f'"{ex}"' for ex in self.config.good_name_examples)
            bad_examples = ', '.join(f'"{ex}"' for ex in self.config.bad_name_examples)
            
            prompt = f"""What SPECIFIC problem or request do these tickets have in common?

TICKETS:
{tickets_text}

Give a 3-5 word name describing the PROBLEM or what users NEED.

RULES:
- Focus on the ACTION or PROBLEM, not just a component
- NO company names (Glovo, Morgan, Helvetia, etc.)
- NO generic words (Management, Issues, Updates, Features)

GOOD: {good_examples}
BAD: {bad_examples}

Category name:"""
            
            try:
                response = self.provider.generate_sync(prompt).strip()
                name = self._clean_cluster_name(response, cluster_id, sample_indices)
                
                # If name is generic, try once more with a simpler prompt
                if self._is_generic_name(name):
                    # Extract key verbs/nouns from tickets for hint
                    hints = self._extract_action_hints(sample_indices)
                    retry_prompt = f"""Name this ticket group in 3-4 words.

Tickets are about: {hints}

DO NOT use words: Management, Issues, Features, Configuration, Updates
Give ONLY the name:"""
                    
                    response = self.provider.generate_sync(retry_prompt).strip()
                    retry_name = self._clean_cluster_name(response, cluster_id, sample_indices)
                    
                    # Use retry name only if it's better (not generic and not nonsense)
                    if not self._is_generic_name(retry_name) and len(retry_name) > 5 and not retry_name.lower().startswith('the '):
                        name = retry_name
                        
            except Exception as e:
                name = f"Group {cluster_id}"
            
            theme = Theme(
                name=name,
                description=f"Cluster of {len(ticket_indices)} related tickets",
                ticket_ids=[self.tickets[i].ticket_id for i in ticket_indices],
                ticket_count=len(ticket_indices),
            )
            themes.append(theme)
            
            self._log(f"   Cluster {cluster_id} ({len(ticket_indices)} tickets) → {name}")
        
        return themes
    
    def _build_result(self, themes: List[Theme], tickets: List[Ticket], outliers: List[int]) -> ClassificationResult:
        """Build the final classification result."""
        # Sort by ticket count
        themes.sort(key=lambda t: t.ticket_count, reverse=True)
        
        # Add outlier info to analysis notes
        notes = f"Smart Agent classification: {len(themes)} themes"
        if outliers:
            outlier_ids = [tickets[i].ticket_id for i in outliers]
            notes += f"\nOutliers for review: {', '.join(outlier_ids[:5])}"
            if len(outlier_ids) > 5:
                notes += f" and {len(outlier_ids) - 5} more"
        
        input_ids = [t.ticket_id for t in tickets]
        result = ClassificationResult(
            themes=themes,
            total_tickets=len(tickets),
            analysis_notes=notes,
            provider=self.provider.provider_name,
            model=self.provider.config.model,
            input_ticket_ids=input_ids,
        )
        
        # Calculate quality
        metrics = QualityMetrics(input_ticket_ids=input_ids)
        result.quality_report = metrics.calculate(
            [t.to_dict() for t in themes],
            len(tickets),
        )
        
        return result
    
    def _learn_from_run(self, result: ClassificationResult):
        """Learn from this classification run."""
        # Store run info
        self.memory.past_runs.append({
            "timestamp": datetime.now().isoformat(),
            "ticket_count": result.total_tickets,
            "theme_count": len(result.themes),
            "quality": result.quality_report.overall_score,
            "themes": [t.name for t in result.themes],
        })
        
        # Learn effective categories
        for theme in result.themes:
            if theme.ticket_count >= self.config.min_tickets_to_learn:
                name = theme.name.lower()
                self.memory.effective_categories[name] = \
                    self.memory.effective_categories.get(name, 0) + 1
        
        # Learn stop words from high-frequency terms that didn't help
        # (This is a simplified heuristic)
        if self.vectorizer:
            feature_names = self.vectorizer.get_feature_names_out()
            # Words that appear in feature names but led to broad clusters might be stop words
            # For now, we don't auto-add stop words (would need user feedback)
        
        # Save memory
        self.memory.save(self.memory_path)
        self._log(f"   Saved memory to {self.memory_path}")
        
        self._record_action(
            "learn",
            {},
            {"categories_learned": len(result.themes)},
            "Updated memory with this run's results"
        )
    
    def _clean_cluster_name(self, response: str, cluster_id: int, sample_indices: List[int]) -> str:
        """Clean up LLM response to extract a clean cluster name."""
        import re
        
        # Take first line
        name = response.split('\n')[0].strip()
        
        # Remove common prefixes
        prefixes = ['NAME:', 'Category:', 'Theme:', 'The category is', 'Based on', 'Answer:', '1.', '2.', '3.', '-', '*', '•']
        for prefix in prefixes:
            if name.lower().startswith(prefix.lower()):
                name = name[len(prefix):].strip()
        
        # Remove quotes, brackets, and clean
        name = name.strip('"\'`[]')
        
        # Take only first part if there are multiple suggestions (comma, "or", quotes)
        for sep in ['", "', "', '", '" or "', "' or '", ', "', ", '", '/"', " or ", ","]:
            if sep in name:
                name = name.split(sep)[0].strip()
        
        # Remove leading numbers, bullets, quotes
        name = re.sub(r'^[\d\.\-\*•"\',;:\s]+', '', name).strip()
        
        # Remove trailing quotes/punctuation
        name = re.sub(r'["\',;:\s]+$', '', name).strip()
        
        # Remove parenthetical suffixes if name is getting too long
        max_len = self.config.max_cluster_name_length
        if len(name) > max_len and '(' in name:
            name = name.split('(')[0].strip()
        
        # Truncate if still too long, but at word boundary
        if len(name) > max_len:
            name = name[:max_len].rsplit(' ', 1)[0]
        
        # Remove trailing incomplete words (prepositions, articles, conjunctions)
        trailing_words = {'in', 'for', 'to', 'and', 'or', 'the', 'a', 'an', 'on', 'with', 'from', 'of', 'by', 'at'}
        words = name.split()
        while words and words[-1].lower().strip('"\'.,') in trailing_words:
            words = words[:-1]
        name = ' '.join(words)
        
        # Final cleanup
        name = re.sub(r'["\',;:\s]+$', '', name).strip()
        
        # Fallback only if empty or too short
        if not name or len(name) < 5 or name.lower().startswith('based on'):
            name = f"Group {cluster_id}"
        
        return name
    
    def _extract_action_hints(self, sample_indices: List[int]) -> str:
        """Extract key action words from tickets to help naming."""
        # Words to skip (generic + domain stop words from config)
        skip_words = {'would', 'could', 'should', 'support', 'request', 'feature', 'please', 'thanks', 'need', 'want'}
        skip_words.update(w.lower() for w in self.config.domain_stop_words)
        
        action_words = []
        for idx in sample_indices[:3]:
            summary = self.tickets[idx].summary.lower()
            for word in summary.split():
                if len(word) > 4 and word not in skip_words:
                    action_words.append(word)
        
        from collections import Counter
        top_words = [w for w, _ in Counter(action_words).most_common(5)]
        return ', '.join(top_words) if top_words else "various requests"
    
    def _is_generic_name(self, name: str) -> bool:
        """Check if a category name is too generic."""
        name_lower = name.lower().strip()
        
        # Generic words that shouldn't end a name (universal, not domain-specific)
        generic_endings = ['management', 'issues', 'updates', 'features', 'requests', 
                          'support', 'configuration', 'operations', 'handling']
        
        # Check if name ends with a generic word
        for word in generic_endings:
            if name_lower.endswith(word):
                return True
        
        # Check exact matches from config
        generic_exact = set(p.lower() for p in self.config.generic_name_patterns)
        if name_lower in generic_exact:
            return True
        
        # Check if name is just a domain stop word (component name only)
        domain_words = set(w.lower() for w in self.config.domain_stop_words)
        name_words = set(name_lower.split())
        if name_words and name_words.issubset(domain_words | {'and', 'or', 'the', 'a'}):
            return True
        
        return False
    
    def _ticket_to_text(self, ticket: Ticket, max_words: Optional[int] = None) -> str:
        """Convert ticket to normalized text."""
        import re
        
        max_words = max_words or self.config.max_words_per_ticket
        text = ticket.summary
        
        if ticket.description:
            desc = ticket.description
            desc = re.sub(r'http[s]?://\S+', '', desc)
            desc = re.sub(r'\S+@\S+', '', desc)
            desc = re.sub(r'[^\w\s]', ' ', desc)
            desc = ' '.join(desc.split())
            
            words = desc.split()[:max_words]
            if words:
                text += " " + " ".join(words)
        
        return text
    
    def get_action_trace(self) -> List[Dict]:
        """Get trace of all actions taken."""
        return [
            {
                "action": a.action,
                "params": a.params,
                "result": a.result,
                "reasoning": a.reasoning,
            }
            for a in self.actions
        ]

