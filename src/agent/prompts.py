"""Prompt templates for ticket classification."""

# =============================================================================
# SYSTEM PROMPTS
# =============================================================================

SYSTEM_PROMPT = """You are an expert ticket classification analyst. Your role is to analyze support tickets, bug reports, and feature requests to identify meaningful themes and categories.

## Your Classification Principles:

1. **Mutual Exclusivity**: Each ticket should belong to exactly ONE theme. Create clear boundaries between themes.

2. **Consistency**: Apply the same classification logic across all tickets. Similar issues must be grouped together.

3. **Meaningful Granularity**: 
   - Avoid overly broad categories like "Bug" or "Issue" 
   - Avoid overly narrow categories that contain only 1-2 tickets
   - Aim for 5-15 themes depending on the dataset size
   - Each theme should represent a coherent problem domain or feature area

4. **Descriptive Naming**: Theme names should be:
   - Specific and actionable (e.g., "Authentication Flow Issues" not "Login Problems")
   - Professional and clear
   - 2-5 words maximum

5. **Evidence-Based**: Base your classification on the actual content of tickets, not assumptions.

## Output Format:
Always respond with valid JSON in the exact format specified. Do not include any text outside the JSON structure."""


GUIDED_SYSTEM_PROMPT = """You are an expert ticket classification analyst. Your role is to classify support tickets into predefined categories while identifying tickets that don't fit existing categories.

## Your Classification Principles:

1. **Use Existing Categories First**: Always try to fit tickets into the provided predefined categories.

2. **Confidence Scoring**: For each ticket assignment, provide a confidence score (0.0 to 1.0):
   - 0.9-1.0: Perfect match, ticket clearly belongs to this category
   - 0.7-0.9: Good match, ticket fits well
   - 0.5-0.7: Moderate match, ticket somewhat fits but could be borderline
   - Below 0.5: Poor match, consider marking as unmatched

3. **Identify Unmatched Tickets**: If a ticket doesn't fit ANY existing category well (confidence < 0.5), mark it as unmatched.

4. **Consistency**: Apply the same classification logic across all tickets.

## Output Format:
Always respond with valid JSON in the exact format specified. Do not include any text outside the JSON structure."""


# =============================================================================
# DISCOVERY MODE PROMPTS (Original behavior with confidence scores)
# =============================================================================

CLASSIFICATION_PROMPT_TEMPLATE = """Categorize these {ticket_count} tickets into themes.

## Tickets:

{tickets_text}

## Instructions:

1. Create 5-12 themes based on common patterns
2. Assign EVERY ticket to exactly one theme
3. Use the EXACT ticket IDs from the input (like FF-25409) - do NOT make up IDs

## JSON Output Format:

```json
{{
  "themes": [
    {{
      "name": "Theme Name",
      "description": "Brief description",
      "ticket_ids": ["FF-25409", "FF-25322"]
    }}
  ]
}}
```

IMPORTANT: Use the exact ticket IDs shown in brackets [FF-XXXXX]. Assign ALL tickets.

Respond with ONLY valid JSON, nothing else."""


REFINEMENT_PROMPT_TEMPLATE = """Review and refine the following ticket classification. Ensure themes are:
- Mutually exclusive (no overlapping categories)
- Consistently applied
- Neither too broad nor too narrow
- Meaningful for stakeholder reporting

## Current Classification:

{current_classification}

## Original Tickets:

{tickets_text}

## Instructions:

1. Identify any tickets that might be miscategorized
2. Merge themes that are too similar
3. Split themes that are too broad
4. Ensure all ticket IDs are correctly assigned
5. Verify ticket counts match the actual assignments

Respond with the refined classification in the same JSON format."""


BATCH_CLASSIFICATION_PROMPT = """Continue classifying tickets using the established themes from the previous batch.

## Established Themes:
{existing_themes}

## New Tickets to Classify:

{tickets_text}

## Instructions:

1. Assign each ticket to the most appropriate existing theme
2. If a ticket doesn't fit any existing theme well, create a new theme for it
3. Maintain consistency with previous classifications
4. Return the complete updated classification including all tickets
5. Include confidence scores for each ticket assignment

Respond with the JSON classification format including confidence_scores."""


# =============================================================================
# GUIDED MODE PROMPTS (Predefined categories with evolution)
# =============================================================================

GUIDED_CLASSIFICATION_PROMPT = """Classify the following tickets into the predefined categories below. 

## Predefined Categories:

{categories_json}

## Tickets to Classify:

{tickets_text}

## Instructions:

1. For each ticket, determine the BEST matching predefined category
2. Assign a confidence score (0.0-1.0) for each assignment
3. If a ticket does NOT fit any category well (confidence < 0.5), add it to the "unmatched_tickets" list
4. Do NOT create new categories - only classify into existing ones or mark as unmatched

## Required JSON Output Format:

```json
{{
  "classifications": [
    {{
      "ticket_id": "TICKET-1",
      "assigned_category": "Category Name",
      "confidence": 0.92,
      "reasoning": "Brief explanation of why this category fits"
    }},
    {{
      "ticket_id": "TICKET-2",
      "assigned_category": null,
      "confidence": 0.35,
      "reasoning": "Does not fit existing categories because..."
    }}
  ],
  "unmatched_tickets": ["TICKET-2", "TICKET-5"],
  "classification_notes": "Brief notes on the classification process"
}}
```

Respond ONLY with the JSON object, no additional text."""


DISCOVER_NEW_CATEGORIES_PROMPT = """Analyze the following unmatched tickets and create NEW categories for them.

These tickets did not fit into the existing categories:

## Existing Categories (for reference - DO NOT reuse these names):
{existing_categories}

## Unmatched Tickets to Categorize:

{unmatched_tickets_text}

## Instructions:

1. Identify common themes among the unmatched tickets
2. Create 1-5 NEW categories that capture these tickets
3. Each new category should have at least 1 ticket (ideally 2+)
4. New category names should be distinct from existing categories
5. Provide confidence scores for each assignment

## Required JSON Output Format:

```json
{{
  "new_themes": [
    {{
      "name": "New Theme Name",
      "description": "Clear description of what this new theme covers",
      "ticket_ids": ["TICKET-2", "TICKET-5"],
      "ticket_count": 2,
      "confidence_scores": {{
        "TICKET-2": 0.88,
        "TICKET-5": 0.79
      }},
      "is_new": true
    }}
  ],
  "discovery_notes": "Explanation of why these new categories were needed"
}}
```

Respond ONLY with the JSON object, no additional text."""


GUIDED_REFINEMENT_PROMPT = """Review the classification results and refine if needed.

## Current Classification Results:

{classification_results}

## Original Tickets:

{tickets_text}

## Existing Categories:

{categories_json}

## Instructions:

1. Check if any tickets were incorrectly classified
2. Verify confidence scores are reasonable
3. Ensure unmatched tickets truly don't fit existing categories
4. Adjust classifications if you find errors

Respond with the refined classification in the same JSON format."""

