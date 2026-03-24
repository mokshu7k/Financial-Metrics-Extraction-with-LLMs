"""Zero-shot prompt templates for baseline extraction."""

from typing import Dict, List, Any, Optional

class ZeroShotPrompt:
    """
    Zero-shot prompt template for extracting financial metrics
    without any context or examples.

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
        """Build the JSON output schema string from the metric dict."""
        percentage_keys = {'gross_margin', 'operating_margin'}
        lines = []
        for key in metrics:
            unit = '"%"' if key in percentage_keys else '"<unit>"'
            lines.append(f'        "{key}": {{"value": <number>, "unit": {unit}}}')
        return "{\n" + ",\n".join(lines) + "\n    }"

    def create_extraction_prompt(
        self,
        company: str,
        quarter: str,
        year: int,
        document_text: str
    ) -> str:
        """
        Create a zero-shot prompt for metric extraction.

        Args:
            company: Company name
            quarter: Quarter (Q1, Q2, Q3, Q4)
            year: Year
            document_text: Full document text

        Returns:
            Formatted prompt string
        """
        metrics = self._get_metrics_for_company(company)
        metrics_list = "\n".join([f"- {label}" for label in metrics.values()])
        json_schema = self._build_json_schema(metrics)

        prompt = f"""You are a financial analyst extracting key metrics from financial documents.

Extract the following metrics from the financial document for {company} for {quarter} {year}:

{metrics_list}

Document:
{document_text}

Instructions:
1. Extract each metric value if present in the document
2. If a metric is not found, return "Not Available"
3. Include the unit (e.g., crores, INR, percentage)
4. For ratios and margins, include the percentage sign
5. Be precise and only extract values explicitly stated in the document

Output format (JSON):
{{
    "company": "{company}",
    "quarter": "{quarter}",
    "year": {year},
    "metrics": {json_schema}
}}

Extract the metrics now:"""

        return prompt

    def create_commentary_extraction_prompt(
        self,
        company: str,
        quarter: str,
        year: int,
        transcript_text: str
    ) -> str:
        """
        Create a zero-shot prompt for extracting management commentary.
        
        Args:
            company: Company name
            quarter: Quarter
            year: Year
            transcript_text: Earnings call transcript
        
        Returns:
            Formatted prompt
        """
        
        prompt = f"""You are analyzing an earnings call transcript for {company} for {quarter} {year}.

Transcript:
{transcript_text}

Extract and summarize the following key discussion points:

1. Revenue Performance: What did management say about revenue growth and drivers?
2. Profitability: Comments on margins, cost management, and profitability trends?
3. Business Outlook: Forward-looking statements and guidance?
4. Key Challenges: Any headwinds or challenges mentioned?
5. Strategic Initiatives: New products, expansions, or strategic priorities?
6. Market Conditions: Comments on market trends and competition?

Provide concise, factual summaries for each point based only on what was explicitly stated in the transcript.

Output format (JSON):
{{
    "company": "{company}",
    "quarter": "{quarter}",
    "year": {year},
    "commentary": {{
        "revenue_performance": "<summary>",
        "profitability": "<summary>",
        "business_outlook": "<summary>",
        "key_challenges": "<summary>",
        "strategic_initiatives": "<summary>",
        "market_conditions": "<summary>"
    }}
}}

Extract the commentary now:"""
        
        return prompt

