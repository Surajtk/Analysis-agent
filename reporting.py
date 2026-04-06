"""Generate an HTML report from chat messages for download."""

import html
from datetime import datetime


def _escape(text: str) -> str:
    return html.escape(text)


def _md_to_html_basic(text: str) -> str:
    """Minimal markdown-to-HTML: bold, italic, tables, lists, line breaks."""
    import re
    text = _escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)

    lines = text.split("\n")
    result = []
    in_table = False
    in_list = False

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("|") and stripped.endswith("|"):
            cols = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= {"-", " ", ":"} for c in cols):
                continue
            if not in_table:
                result.append('<table class="data-table"><tr>')
                result.append("".join(f"<th>{c}</th>" for c in cols))
                result.append("</tr>")
                in_table = True
            else:
                result.append("<tr>")
                result.append("".join(f"<td>{c}</td>" for c in cols))
                result.append("</tr>")
            continue
        elif in_table:
            result.append("</table>")
            in_table = False

        if stripped.startswith("- "):
            if not in_list:
                result.append("<ul>")
                in_list = True
            result.append(f"<li>{stripped[2:]}</li>")
            continue
        elif in_list:
            result.append("</ul>")
            in_list = False

        if stripped:
            result.append(f"<p>{stripped}</p>")
        else:
            result.append("<br/>")

    if in_table:
        result.append("</table>")
    if in_list:
        result.append("</ul>")
    return "\n".join(result)


CSS = """
body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    max-width: 800px; margin: 40px auto; padding: 0 20px;
    color: #1a1a1a; line-height: 1.6;
}
h1 { color: #e10600; border-bottom: 3px solid #e10600; padding-bottom: 10px; }
h2 { color: #333; margin-top: 30px; }
.message { margin: 15px 0; padding: 15px; border-radius: 8px; }
.user { background: #f0f4ff; border-left: 4px solid #4a6cf7; }
.assistant { background: #f8f9fa; border-left: 4px solid #e10600; }
.role-label { font-weight: bold; font-size: 0.85em; text-transform: uppercase; color: #666; margin-bottom: 5px; }
.data-table { border-collapse: collapse; margin: 10px 0; width: 100%; }
.data-table th, .data-table td { border: 1px solid #ddd; padding: 8px; text-align: left; }
.data-table th { background: #f5f5f5; }
.footer { margin-top: 40px; padding-top: 15px; border-top: 1px solid #ddd; font-size: 0.8em; color: #999; }
@media print { body { margin: 0; } .message { break-inside: avoid; } }
"""


def generate_report_html(messages: list) -> str:
    """Build an HTML report string from a list of chat messages."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [
        "<!DOCTYPE html><html><head>",
        f"<meta charset='utf-8'><title>Analysis Report - {now}</title>",
        f"<style>{CSS}</style>",
        "</head><body>",
        "<h1>Analysis Report</h1>",
        f"<p><em>Generated {now}</em></p>",
    ]

    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")
        if not content:
            continue
        role_label = "You" if role == "user" else "Assistant"
        css_class = role if role in ("user", "assistant") else "assistant"
        parts.append(
            f'<div class="message {css_class}">'
            f'<div class="role-label">{role_label}</div>'
            f'{_md_to_html_basic(content)}'
            f'</div>'
        )

    parts.append(
        f'<div class="footer">Analysis agent report &bull; {now}</div>'
        "</body></html>"
    )
    return "\n".join(parts)
