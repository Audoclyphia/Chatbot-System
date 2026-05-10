from typing import List, Dict, Any

def register(mcp):
    @mcp.tool()
    def format_kg_context(nodes: List[Dict[str, Any]]) -> Dict[str, str]:
        """Convert a list of KG node dicts into a readable context block for the LLM.

        Args:
            nodes: List of node dicts. 
        Returns:
            A markdown-style multi-line string ready to be injected into the
            system prompt as ``{kg_context}``.
        """
        if not nodes:
            return {"kg_context": "No relevant nodes were retrieved from the Knowledge Graph."}

        lines: List[str] = []

        for i, node in enumerate(nodes, start=1):
            uri          = node.get("uri", "N/A")
            name         = node.get("name", "N/A")
            kind         = node.get("kind", "N/A")
            file_path    = node.get("file_path", "N/A")
            score        = node.get("score")
            purpose      = node.get("summary_purpose") or node.get("summary", "")
            Code_snippet = node.get("code_snippet", "")

            score_str = f"  | score: {round(float(score), 4)}" if score is not None else ""

            lines.append(f"### [{i}] {name} ({kind}){score_str}")
            lines.append(f"- **URI:** `{uri}`")
            lines.append(f"- **File:** `{file_path}`")
            if purpose:
                lines.append(f"- **Purpose:** {purpose}")
            lines.append("")   
            if Code_snippet:
                lines.append(f"- **Code Snippet:** `{Code_snippet}`")       

        return {"kg_context": "\n".join(lines).rstrip()}
