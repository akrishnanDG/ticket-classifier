# 🎫 Ticket Classification Agent

An LLM-powered agent that analyzes support tickets, bug reports, and feature requests to categorize them into meaningful, mutually exclusive themes.

## Features

- **🧠 Smart Agent Mode** (Recommended): Autonomous classification with TF-IDF clustering + LLM naming
- **Multi-LLM Support**: Works with Ollama (local, default), OpenAI (ChatGPT), and Anthropic (Claude)
- **Multiple Classification Modes**:
  - **Smart Mode**: Self-correcting agent with clustering + LLM (best quality)
  - **Discovery Mode**: Pure LLM-based theme discovery
  - **Guided Mode**: Uses predefined categories with automatic new category discovery
  - **Fast Mode**: Two-step essence extraction + clustering (fastest)
- **Self-Validation**: Detects generic names and retries with improved prompts
- **Memory & Learning**: Learns effective stop words and categories from past runs
- **Historical Comparison**: Compare runs over time to track volume trends
- **Quality Metrics**: Automatic scoring with coverage, balance, granularity, and consistency metrics
- **Domain Customization**: Configure stop words, generic patterns via `config.yaml`
- **Multiple Output Formats**: Table, JSON, CSV, and Markdown exports

## Installation

### Prerequisites

- Python 3.9+
- Ollama (for local inference) or API keys for OpenAI/Anthropic

### Setup

```bash
# Clone or navigate to the project
cd "Ticket Classification Agent"

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Option 1: Install as a CLI tool (recommended)
pip install -e .

# Option 2: Install dependencies only
pip install -r requirements.txt

# Copy environment template and add your API keys
cp env.example .env
# Edit .env with your API keys
```

### Ollama Setup (Default Provider)

```bash
# Install Ollama from https://ollama.ai
# Pull a model
ollama pull llama3.2

# Ollama runs locally - no API key needed!
```

## Usage

### Basic Usage

```bash
# RECOMMENDED: Smart Agent mode (best quality)
ticket-classify smart tickets.csv -o results.json

# Or using python directly
python main.py smart tickets.csv -o results.json

# Using OpenAI for naming
ticket-classify smart tickets.csv -p openai -o results.json

# Classic discovery mode
ticket-classify classify tickets.csv -o results.json
```

### Command Options

```bash
ticket-classify [OPTIONS] COMMAND [ARGS]...

Commands:
  smart      🧠 Smart Agent classification (recommended)
  classify   Classify tickets (discovery or guided mode)
  compare    Compare multiple runs for trend analysis
  merge      Merge categories from multiple runs
  validate   Validate a CSV file format
  health     Check if LLM provider is running and healthy
  providers  List available LLM providers
  models     Show recommended models for a provider

# Classification options:
ticket-classify classify [OPTIONS] CSV_FILE

Options:
  -c, --categories PATH                   Use predefined categories (enables guided mode)
  -p, --provider [ollama|openai|claude]   LLM provider (default: ollama)
  -m, --model TEXT                        Model name (uses provider default)
  -f, --format [table|json|csv|markdown]  Output format (default: table)
  -o, --output PATH                       Save results to file
  -t, --temperature FLOAT                 LLM temperature 0.0-1.0 (default: 0.3)
  -b, --batch-size INTEGER                Tickets per batch (default: 50)
  --confidence-threshold FLOAT            Min confidence for category assignment (default: 0.5)
  --no-new-categories                     Don't create new categories (guided mode)
  --no-refine                             Skip refinement pass
  --no-metrics                            Skip quality metrics calculation
  --fast                                  Use fast two-step mode (3-4x faster)
  -w, --workers INTEGER                   Parallel workers for fast mode (default: 4)
  -v, --verbose                           Enable debug logging
  --api-key TEXT                          API key (or use env vars)
  -V, --version                           Show version and exit
```

### Examples

```bash
# SMART AGENT (recommended) - Best quality classification
ticket-classify smart tickets.csv -o results.json

# Smart Agent with GPT-4 for naming (best names)
ticket-classify smart tickets.csv -p openai -m gpt-4o -o results.json

# Smart Agent with memory (learns over time)
ticket-classify smart tickets.csv --memory agent_memory.json -o results.json

# DISCOVERY MODE - Pure LLM classification
ticket-classify classify tickets.csv -o baseline.json

# GUIDED MODE - Use existing categories
ticket-classify classify new_tickets.csv --categories baseline.json -o week2.json

# COMPARE multiple runs
ticket-classify compare week1.json week2.json week3.json

# MERGE categories from multiple runs
ticket-classify merge week1.json week2.json week3.json -o master_categories.json

# Other commands
ticket-classify validate tickets.csv
ticket-classify health
ticket-classify providers
```

## Classification Modes

| Mode | Command | Best For | Speed |
|------|---------|----------|-------|
| **🧠 Smart Agent** | `smart` | Most cases - best quality | ⚡⚡ |
| **Discovery** | `classify` | Small datasets, powerful LLMs | ⚡ |
| **Fast** | `classify --fast` | Large datasets, local models | ⚡⚡⚡ |
| **Guided** | `classify -c prev.json` | Tracking over time | ⚡⚡ |

### 🧠 Smart Agent Mode (Recommended)

The Smart Agent uses a hybrid approach: **TF-IDF clustering** for grouping + **LLM** for naming. It's autonomous and self-correcting.

```bash
# Basic usage
ticket-classify smart tickets.csv -o results.json

# With memory (learns from past runs)
ticket-classify smart tickets.csv --memory agent_memory.json -o results.json

# Using GPT-4 for better naming
ticket-classify smart tickets.csv -p openai -m gpt-4o -o results.json
```

**How it works:**

1. **Analyze** - Scans tickets to find high-frequency words
2. **TF-IDF Vectorization** - Creates feature vectors with domain stop words
3. **Optimal Clustering** - Tests 8-15 clusters, picks best silhouette score
4. **Self-Validation** - Checks for oversized clusters, outliers
5. **LLM Naming** - Names each cluster with specific, actionable titles
6. **Retry on Generic** - If name is generic ("Management"), asks LLM again
7. **Learn** - Saves effective patterns to memory for future runs

**Benefits:**
- ✅ Best quality names (self-correcting)
- ✅ No hallucination (clustering is deterministic)
- ✅ Works great with local models (Mistral, Llama)
- ✅ Learns from past runs
- ✅ Configurable via `config.yaml`

### Discovery Mode

Pure LLM-based theme discovery:

```bash
ticket-classify classify tickets.csv -o results.json
```

### Fast Mode

Uses a two-step approach that's 3-4x faster and more reliable with local Ollama models:

```bash
# Fast mode with phi3:mini (recommended for speed)
ticket-classify classify tickets.csv --fast -m phi3:mini -o results.json

# Fast mode with mistral (better quality)
ticket-classify classify tickets.csv --fast -m mistral -o results.json
```

**How it works:**
1. **Step 1 - Extract Essence**: Extracts structured signals from each ticket (component, type, keywords)
2. **Step 2 - Cluster**: Groups tickets by component and keywords

**Benefits:**
- ⚡ 3-4x faster than standard mode
- ✅ More reliable JSON generation
- 📊 Better coverage (typically 100%)

### Guided Mode

Uses predefined categories from a previous run. Unmatched tickets are automatically grouped into new categories:

```bash
# Week 1: Create baseline
ticket-classify classify week1.csv -o baseline.json

# Week 2: Use baseline categories (will discover new ones if needed)
ticket-classify classify week2.csv --categories baseline.json -o week2.json

# Week 3: Chain continues with evolving categories
ticket-classify classify week3.csv --categories week2.json -o week3.json
```

**Output format is consistent** - the output of one run can be used as input for the next!

### When to Use Each Mode

| Scenario | Recommended Mode |
|----------|------------------|
| First time classifying tickets | `smart` |
| Weekly/monthly tracking | `guided` (chain from previous run) |
| Large dataset (500+ tickets) | `smart` or `--fast` |
| Need highest quality names | `smart -p openai -m gpt-4o` |
| Quick iteration/testing | `--fast -m phi3:mini` |
| Comparing different LLMs | `classify` with different `-p` |

## Historical Comparison

Track how ticket volume changes over time:

```bash
ticket-classify compare week1.json week2.json week3.json
```

**Output:**

```
╔════════════════════════════════════════════════════════════════╗
║            Comparing 3 Classification Runs                      ║
╚════════════════════════════════════════════════════════════════╝

Summary:
  Total tickets per run: [100, 120, 145]
  Categories per run: [6, 7, 8]
  New categories: Mobile Compatibility, Database Issues

                        Category Trends
┏━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━┓
┃ Category               ┃ Run 1 ┃ Run 2 ┃ Run 3 ┃ Trend      ┃ Change  ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━┩
│ Authentication Issues  │   15  │   22  │   35  │ ▲ UP       │  +133%  │
│ Performance Problems   │   20  │   18  │   12  │ ▼ DOWN     │   -40%  │
│ Feature Requests       │   25  │   28  │   30  │ ─ stable   │   +20%  │
│ Mobile Compatibility   │    -  │    8  │   15  │ ✨ NEW     │     -   │
└────────────────────────┴───────┴───────┴───────┴────────────┴─────────┘

Insights:
  ⚠️  'Authentication Issues' increased 133% over 3 runs - investigate root cause
  ✅ 'Performance Problems' decreased 40% - positive trend
  📈 New category 'Mobile Compatibility' emerged and is growing - monitor closely
```

## CSV Format

The input CSV should contain ticket data with these columns (auto-detected):

| Column Type | Accepted Names |
|-------------|----------------|
| **Ticket ID** | `ticket_id`, `id`, `key`, `issue_key` |
| **Summary** | `summary`, `title`, `subject`, `name` |
| **Description** | `description`, `desc`, `body`, `content` (optional) |

### Example CSV

```csv
ticket_id,summary,description
PROJ-101,Login button not working,Users cannot click the login button on mobile devices
PROJ-102,Add dark mode,Feature request for dark mode support
PROJ-103,Password reset broken,Reset emails are not being sent
```

## Output Format

The classification output includes:

- **Theme Name**: Clear, actionable category name (2-5 words)
- **Description**: What this theme covers
- **Ticket Count**: Number of tickets in this theme
- **Ticket IDs**: List of all ticket IDs in the theme

### Sample Output (Smart Agent)

```
🧠 Smart Classification Agent
Provider: ollama | Model: mistral
Input: tickets.csv (84 tickets)

🤖 Smart Agent starting classification
   Tickets: 84
   Memory: 5 past runs, 12 learned stop words

📊 Step 1: Analyzing data...
🔤 Step 2: Building TF-IDF vectors...
🎯 Step 3: Finding optimal cluster count...
   Best: 15 clusters (silhouette: 0.065)
📦 Step 4: Clustering into 15 groups...
✅ Step 5: Validating results...
🔍 Step 6: Detecting outliers...
🏷️ Step 7: Naming 15 clusters...
   Cluster 1 (8 tickets) → Password Reset Failures
   Cluster 2 (9 tickets) → API Rate Limit Errors
   ...
🧠 Step 8: Learning from this run...

============================================================
✅ Classification complete!
   Themes: 15
   Quality: 100%

╭───────────────────┬────────────────────────────────────┬───────────╮
│ Theme             │ Description                        │ Tickets   │
├───────────────────┼────────────────────────────────────┼───────────┤
│ Password Reset    │ Cluster of 8 related tickets       │ TICK-265, │
│ Failures          │                                    │ TICK-144..│
│ API Rate Limit    │ Cluster of 6 related tickets       │ TICK-409, │
│ Errors            │                                    │ TICK-572..│
│ Dashboard Loading │ Cluster of 6 related tickets       │ TICK-146, │
│ Issues            │                                    │ TICK-942..│
│ ...               │                                    │           │
╰───────────────────┴────────────────────────────────────┴───────────╯
```

## Quality Metrics

Every classification includes quality scores to help you assess the output:

### Metrics Explained

| Metric | Description | What to Look For |
|--------|-------------|------------------|
| **Overall Score** | Weighted average of key metrics | ≥85% = Excellent, ≥70% = Good |
| **Coverage** | % of tickets assigned to themes | Should be 100% |
| **Granularity** | Appropriate number of themes | Penalizes too few or too many |
| **Consistency** | No duplicate ticket assignments | Should be 100% |
| **Balance** *(info only)* | Distribution across themes | Informational - uneven is normal |

> **Note**: Balance is shown for information but not included in the overall score. Real-world tickets naturally cluster around specific issues (e.g., a major bug could cause 80% of tickets in one category).

### Quality Levels

- **Excellent** (≥85%): High-quality classification ready for use
- **Good** (≥70%): Acceptable quality, minor improvements possible
- **Fair** (≥50%): Review recommendations before using
- **Poor** (<50%): Consider re-running with different parameters

### Sample Quality Output

```
                    Quality Metrics                     
┏━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric      ┃ Score              ┃ Description                  ┃
┡━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Overall     │ 87%                │ Quality: EXCELLENT           │
│ Coverage    │ ████████████ 100%  │ All tickets assigned         │
│ Balance     │ ████████░░░░  78%  │ Even distribution            │
│ Granularity │ ██████████░░  90%  │ Appropriate theme count      │
│ Consistency │ ████████████ 100%  │ No duplicate assignments     │
└─────────────┴────────────────────┴──────────────────────────────┘

Theme sizes: min=2, avg=4.2, max=7 | Singleton themes: 0 | Largest theme: 28%

Recommendations:
  ✅ Classification quality looks good!
```

### Recommendations

The system provides actionable recommendations when issues are detected:
- Unassigned tickets
- Duplicate assignments
- Unbalanced distribution
- Too broad/narrow themes
- Singleton themes (only 1 ticket)

## Architecture

```
src/
├── llm_providers/           # LLM backend abstraction
│   ├── base.py              # Abstract provider interface
│   ├── ollama_provider.py   # Ollama with retry & health check
│   ├── openai_provider.py
│   ├── claude_provider.py
│   └── factory.py           # Provider factory
├── agent/                   # Core classification logic
│   ├── smart_agent.py       # 🧠 Smart Agent (TF-IDF + LLM naming)
│   ├── classifier.py        # Standard classification agent
│   ├── fast_classifier.py   # Fast two-step classifier
│   ├── embedding_classifier.py  # Sentence embedding classifier
│   ├── essence_extractor.py # Structured essence extraction
│   ├── guided_classifier.py # Guided mode classifier
│   ├── memory.py            # Agent memory system
│   └── prompts.py           # Prompt engineering
├── comparison/              # Historical comparison
│   ├── comparator.py        # Run comparison engine
│   └── insights.py          # Trend analysis
├── metrics/                 # Quality assessment
│   └── quality_metrics.py   # Scoring algorithms
├── utils/                   # Utilities
│   ├── text_processor.py    # Text cleaning & normalization
│   ├── data_loader.py       # CSV loading & validation
│   └── retry.py             # Retry with exponential backoff
├── output/                  # Output formatting
│   └── formatter.py         # Multi-format output
├── config.py                # Centralized configuration
└── cli.py                   # CLI entry point
tests/                       # Test suite
├── test_data_loader.py
├── test_essence_extractor.py
└── test_retry.py
config.yaml                  # User configuration
config.yaml.example          # Configuration template
```

### Smart Agent Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                      Smart Agent Pipeline                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. LOAD        tickets.csv → [Ticket objects]                  │
│       ↓                                                          │
│  2. PREPROCESS  Clean text, limit words, combine fields         │
│       ↓                                                          │
│  3. VECTORIZE   TF-IDF with domain stop words + bigrams         │
│       ↓                                                          │
│  4. CLUSTER     Test k=8..15, pick best silhouette score        │
│       ↓                                                          │
│  5. VALIDATE    Check cluster sizes, detect outliers            │
│       ↓                                                          │
│  6. NAME        LLM names each cluster (with retry if generic)  │
│       ↓                                                          │
│  7. LEARN       Save patterns to memory for future runs         │
│       ↓                                                          │
│  8. OUTPUT      results.json + formatted table                  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Classification Principles

The agent follows these principles for high-quality classification:

1. **Mutual Exclusivity**: Each ticket belongs to exactly one theme
2. **Consistency**: Similar issues are grouped together
3. **Meaningful Granularity**: 8-15 themes depending on dataset diversity
4. **Specific Naming**: Actionable names (not "Management" or "Issues")
5. **Self-Correction**: Detects generic names and retries with improved prompts
6. **Domain-Aware**: Configurable stop words for your specific domain

## Configuration

### Config File

Create a `config.yaml` to customize defaults:

```bash
# Initialize config file from template
ticket-classify config --init

# Show current configuration
ticket-classify config --show
```

Example `config.yaml`:

```yaml
provider:
  default: ollama
  ollama:
    base_url: "http://localhost:11434"
    default_model: "mistral"
    timeout: 120

classification:
  temperature: 0.3
  batch_size: 50

# Smart Agent configuration
smart_agent:
  min_clusters: 8
  max_clusters: 15
  
  # Domain-specific customization
  domain:
    # Words to exclude from TF-IDF (your product/company terms)
    # Add words that appear in most tickets but don't help classification
    stop_words: []
    #  - your_product_name
    #  - your_company_name
    
    # Patterns to reject in cluster names
    generic_patterns:
      - management
      - issues
      - features
      - updates
      - requests
    
    # Guide the LLM with examples
    good_name_examples:
      - "Password Reset Failures"
      - "API Rate Limit Errors"
      - "Dashboard Loading Issues"
    
    bad_name_examples:
      - "General Issues"
      - "Feature Requests"
      - "Bug Reports"

quality:
  min_themes_ratio: 0.1
  max_themes_ratio: 0.4
```

See `config.yaml.example` for all available options.

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `OLLAMA_BASE_URL` | Custom Ollama URL (default: http://localhost:11434) |
| `OLLAMA_API_KEY` | Ollama API key (for remote/hosted Ollama) |
| `TICKET_CLASSIFY_PROVIDER` | Default provider |
| `TICKET_CLASSIFY_TEMPERATURE` | Default temperature |
| `TICKET_CLASSIFY_BATCH_SIZE` | Default batch size |

## Development

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-cov

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Health Check

Before running classification, verify your LLM provider is working:

```bash
# Check Ollama
ticket-classify health -m phi3:mini

# Example output:
# ✓ Ollama running, model 'phi3:mini' available
# Available models:
#   • phi3:mini
#   • mistral:latest
#   • llama3.2:latest
```

### Recommended Models

| Model | Speed | Naming Quality | Best For |
|-------|-------|----------------|----------|
| `gpt-4o` | ⚡⚡ | ⭐⭐⭐ Excellent | Best naming quality (API) |
| `claude-3-5-sonnet` | ⚡⚡ | ⭐⭐⭐ Excellent | Best naming quality (API) |
| `mistral` | ⚡⚡⚡ | ⭐⭐ Good | Smart Agent (local, recommended) |
| `llama3.2` | ⚡⚡ | ⭐⭐ Good | Smart Agent (local) |
| `phi3:mini` | ⚡⚡⚡⚡ | ⭐ Basic | Fast mode only |

> **Tip**: For Smart Agent, the LLM only names clusters (15 calls max), so even slower models work well. Use `mistral` locally or `gpt-4o` for best names.

## License

MIT License - See LICENSE file for details.

