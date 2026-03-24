"""RAG prompt templates that incorporate retrieved context."""

from typing import Dict, List, Any

class RAGPrompt:
    """
    RAG-based prompts that use retrieved document chunks
    for context-aware extraction.

    Metrics are loaded from config.yaml so the prompt is fully company-agnostic:
    universal metrics are applied to every company, and any extra metrics defined
    under ``metrics.per_company.<COMPANY>`` are appended automatically.
    """

    def __init__(self, config_path: str = "config.yaml"):
        from ..utils.config_loader import ConfigLoader
        self._config = ConfigLoader(config_path)

    def _get_metrics_for_company(self, company: str) -> Dict[str, str]:
        """Return {metric_key: label} for universal + company-specific metrics."""
        metrics: Dict[str, str] = {}
        for key, cfg in self._config.get('metrics.universal', {}).items():
            metrics[key] = cfg.get('label', key)
        per_company = self._config.get('metrics.per_company', {})
        for key, cfg in per_company.get(company.upper(), {}).items():
            metrics[key] = cfg.get('label', key)
        return metrics

    def _build_json_schema(self, metrics: Dict[str, str]) -> str:
        """Build the RAG JSON output schema (includes source_context and confidence)."""
        percentage_keys = {'gross_margin', 'operating_margin'}
        lines = []
        for key in metrics:
            unit = '"%"' if key in percentage_keys else '"<unit>"'
            lines.append(
                f'        "{key}": {{\n'
                f'            "value": <number>,\n'
                f'            "unit": {unit},\n'
                f'            "source_context": <context_number>,\n'
                f'            "confidence": "<high/medium/low>"\n'
                f'        }}'
            )
        return "{\n" + ",\n".join(lines) + "\n    }"

    def create_extraction_prompt(
        self,
        company: str,
        quarter: str,
        year: int,
        query: str,
        retrieved_contexts: List[Dict[str, Any]]
    ) -> str:
        """
        Create RAG prompt with retrieved context chunks.

        Args:
            company: Company name
            quarter: Quarter
            year: Year
            query: User query/task
            retrieved_contexts: List of retrieved chunks with metadata

        Returns:
            Formatted RAG prompt
        """
        
        # Format retrieved contexts
        contexts_text = ""
        for i, context in enumerate(retrieved_contexts, 1):
            contexts_text += f"""
Context {i} (Relevance Score: {context.get('score', 0):.3f}):
Source: {context.get('document_type', 'Unknown')} - {context.get('section_type', 'General')}
Content:
{context.get('content', '')}

---
"""
        metrics = self._get_metrics_for_company(company)
        metrics_list = "\n".join([f"- {label}" for label in metrics.values()])
        json_schema = self._build_json_schema(metrics)

        prompt = f"""You are a financial analyst extracting information from financial documents.

**Task:** {query}

**Company:** {company}
**Quarter:** {quarter}
**Year:** {year}

**Retrieved Relevant Contexts:**
{contexts_text}

**Instructions:**
1. Use ONLY the information provided in the contexts above
2. Extract the requested financial metrics accurately
3. If a metric is not found in any context, mark it as "Not Available"
4. Cite which context number you used for each metric
5. Maintain the original units and formatting

**Expected Metrics to Extract:**
{metrics_list}

**Output Format (JSON):**
{{
    "company": "{company}",
    "quarter": "{quarter}",
    "year": {year},
    "extraction_metadata": {{
        "num_contexts_used": <number>,
        "primary_source": "<context number>",
        "confidence": "<high/medium/low>"
    }},
    "metrics": {json_schema}
}}

Extract the metrics now:"""

        return prompt

    def create_commentary_extraction_prompt(
        self,
        company: str,
        quarter: str,
        year: int,
        query: str,
        retrieved_contexts: List[Dict[str, Any]]
    ) -> str:
        """
        Create RAG prompt for extracting commentary from transcripts.
        """

        # Format contexts
        contexts_text = ""
        for i, context in enumerate(retrieved_contexts, 1):
            section_type = context.get('section_type', 'Unknown')
            contexts_text += f"""
Context {i} (Section: {section_type}, Score: {context.get('score', 0):.3f}):
{context.get('content', '')}

---
"""

        prompt = f"""You are analyzing earnings call transcript excerpts.

**Task:** {query}

**Company:** {company}
**Quarter:** {quarter}
**Year:** {year}

**Retrieved Relevant Contexts:**
{contexts_text}

**Instructions:**
1. Analyze the provided transcript excerpts
2. Extract key management commentary on the requested topics
3. Cite which context contains each piece of information
4. Only use information explicitly stated in the contexts
5. Maintain factual accuracy - do not infer or speculate

**Topics to Extract:**
1. Revenue Performance and Drivers
2. Profitability and Margin Trends
3. Business Outlook and Guidance
4. Challenges and Headwinds
5. Strategic Initiatives
6. Market Conditions

**Output Format (JSON):**
{{
    "company": "{company}",
    "quarter": "{quarter}",
    "year": {year},
    "extraction_metadata": {{
        "num_contexts_analyzed": <number>,
        "section_types_covered": ["<type1>", "<type2>"],
        "confidence": "<high/medium/low>"
    }},
    "commentary": {{
        "revenue_performance": {{
            "summary": "<concise summary>",
            "key_points": ["<point 1>", "<point 2>"],
            "source_contexts": [<context_numbers>]
        }},
        "profitability": {{
            "summary": "<concise summary>",
            "key_points": ["<point 1>", "<point 2>"],
            "source_contexts": [<context_numbers>]
        }},
        "business_outlook": {{
            "summary": "<concise summary>",
            "key_points": ["<point 1>", "<point 2>"],
            "source_contexts": [<context_numbers>]
        }},
        "key_challenges": {{
            "summary": "<concise summary>",
            "key_points": ["<point 1>", "<point 2>"],
            "source_contexts": [<context_numbers>]
        }},
        "strategic_initiatives": {{
            "summary": "<concise summary>",
            "key_points": ["<point 1>", "<point 2>"],
            "source_contexts": [<context_numbers>]
        }},
        "market_conditions": {{
            "summary": "<concise summary>",
            "key_points": ["<point 1>", "<point 2>"],
            "source_contexts": [<context_numbers>]
        }}
    }}
}}

Extract the commentary now:"""
        
        return prompt
    
    @staticmethod
    def create_hybrid_prompt(
        company: str,
        quarter: str,
        year: int,
        query: str,
        financial_contexts: List[Dict[str, Any]],
        transcript_contexts: List[Dict[str, Any]]
    ) -> str:
        """
        Create hybrid RAG prompt using both financial filings and transcripts.
        """
        
        # Format financial contexts
        financial_text = "**Financial Filing Contexts:**\n"
        for i, context in enumerate(financial_contexts, 1):
            financial_text += f"\nFinancial Context {i}:\n{context.get('content', '')}\n---\n"
        
        # Format transcript contexts
        transcript_text = "\n**Earnings Call Transcript Contexts:**\n"
        for i, context in enumerate(transcript_contexts, 1):
            transcript_text += f"\nTranscript Context {i}:\n{context.get('content', '')}\n---\n"
        
        prompt = f"""You are a comprehensive financial analyst with access to both quantitative and qualitative data.

**Task:** {query}

**Company:** {company}
**Quarter:** {quarter}
**Year:** {year}

{financial_text}

{transcript_text}

**Instructions:**
1. Combine insights from both financial filings and management commentary
2. Extract quantitative metrics from financial contexts
3. Extract qualitative insights from transcript contexts
4. Cross-reference information between sources when possible
5. Provide a comprehensive analysis

**Output:**
Provide both extracted metrics AND management commentary that contextualizes the numbers.

{{
    "company": "{company}",
    "quarter": "{quarter}",
    "year": {year},
    "metrics": {{
        // Financial metrics as before
    }},
    "commentary": {{
        // Management commentary as before
    }},
    "synthesis": {{
        "key_insights": ["<insight 1>", "<insight 2>"],
        "performance_narrative": "<how metrics and commentary align>",
        "notable_discrepancies": "<any gaps between numbers and narrative>"
    }}
}}

Provide your comprehensive analysis:"""
        
        return prompt