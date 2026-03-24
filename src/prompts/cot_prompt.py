"""Chain-of-thought prompt templates for step-by-step reasoning."""

from typing import Dict, List, Any

class ChainOfThoughtPrompt:
    """
    Chain-of-thought prompts that guide the model through
    step-by-step reasoning for more accurate extraction.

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
        """Build the CoT JSON output schema (includes source field)."""
        percentage_keys = {'gross_margin', 'operating_margin'}
        lines = []
        for key in metrics:
            unit = '"%"' if key in percentage_keys else '"<unit>"'
            lines.append(
                f'        "{key}": {{"value": <number>, "unit": {unit}, "source": "<where found>"}}'
            )
        return "{\n" + ",\n".join(lines) + "\n    }"

    def create_extraction_prompt(
        self,
        company: str,
        quarter: str,
        year: int,
        document_text: str
    ) -> str:
        """
        Create a CoT prompt with reasoning steps for metric extraction.
        """
        metrics = self._get_metrics_for_company(company)
        json_schema = self._build_json_schema(metrics)

        # Build numbered step-2 list from the metric labels
        step2_items = []
        for i, (key, label) in enumerate(metrics.items(), 1):
            step2_items.append(
                f"{i}. {label}\n"
                f"   - Location in document: [specify section/table]\n"
                f"   - Value found: [number with unit]"
            )
        step2_text = "\n\n".join(step2_items)

        prompt = f"""You are a financial analyst extracting metrics from a financial document.
Follow these steps carefully:

**Document Context:**
Company: {company}
Quarter: {quarter}
Year: {year}

**Document:**
{document_text}

**Step 1: Identify Document Structure**
First, identify what sections are present in this document:
- Is this a quarterly financial results statement?
- What tables or sections contain financial metrics?
- Where are the key metrics located?

**Step 2: Extract Financial Metrics**
For each metric below, explain where you found it:

{step2_text}

**Step 3: Verify and Cross-check**
- Do the numbers make logical sense?
- Are units consistent?
- Are there any obvious errors or misreadings?

**Step 4: Final Output**
Provide the extracted metrics in JSON format:

{{
    "company": "{company}",
    "quarter": "{quarter}",
    "year": {year},
    "reasoning": {{
        "document_type": "<identified type>",
        "key_sections_found": ["<section 1>", "<section 2>"],
        "confidence": "<high/medium/low>"
    }},
    "metrics": {json_schema}
}}

Now, work through each step and provide your analysis:"""

        return prompt

    def create_commentary_extraction_prompt(
        self,
        company: str,
        quarter: str,
        year: int,
        transcript_text: str
    ) -> str:
        """
        Create CoT prompt for extracting management commentary with reasoning.
        """
        
        prompt = f"""You are analyzing an earnings call transcript. Use step-by-step reasoning.

**Context:**
Company: {company}
Quarter: {quarter}
Year: {year}

**Transcript:**
{transcript_text}

**Step 1: Identify Speakers and Sections**
- Who are the key speakers? (CEO, CFO, etc.)
- What are the main sections? (prepared remarks, Q&A)

**Step 2: Extract Key Themes**
For each theme, identify specific quotes or statements:

1. **Revenue Performance**
   - What specific numbers or percentages were mentioned?
   - What drivers were cited (new products, market expansion, etc.)?
   - Your reasoning: [explain]

2. **Profitability Trends**
   - Were margins discussed?
   - Any cost reduction initiatives mentioned?
   - Your reasoning: [explain]

3. **Future Outlook**
   - Any guidance provided for next quarter/year?
   - Growth targets or expectations?
   - Your reasoning: [explain]

4. **Challenges Mentioned**
   - What headwinds or risks were discussed?
   - How is management addressing them?
   - Your reasoning: [explain]

5. **Strategic Initiatives**
   - New products or launches?
   - Expansion plans?
   - Your reasoning: [explain]

**Step 3: Synthesize Findings**
Combine the above into concise summaries.

**Step 4: Final Output**
{{
    "company": "{company}",
    "quarter": "{quarter}",
    "year": {year},
    "reasoning": {{
        "transcript_quality": "<assessment>",
        "key_speakers": ["<speaker 1>", "<speaker 2>"],
        "confidence": "<high/medium/low>"
    }},
    "commentary": {{
        "revenue_performance": {{"summary": "<text>", "key_quote": "<quote>"}},
        "profitability": {{"summary": "<text>", "key_quote": "<quote>"}},
        "business_outlook": {{"summary": "<text>", "key_quote": "<quote>"}},
        "key_challenges": {{"summary": "<text>", "key_quote": "<quote>"}},
        "strategic_initiatives": {{"summary": "<text>", "key_quote": "<quote>"}},
        "market_conditions": {{"summary": "<text>", "key_quote": "<quote>"}}
    }}
}}

Work through the steps now:"""
        
        return prompt
