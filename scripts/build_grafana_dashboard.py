import json
from pathlib import Path


DATASOURCE = {
    "type": "prometheus",
    "uid": "platform-prometheus"
}


def panel(
    panel_id,
    title,
    query,
    legend,
    unit="short"
):

    return {
        "id": panel_id,
        "title": title,
        "type": "timeseries",
        "datasource": DATASOURCE,
        "gridPos": {
            "x": ((panel_id - 1) % 2) * 12,
            "y": ((panel_id - 1) // 2) * 8,
            "w": 12,
            "h": 8
        },
        "targets": [
            {
                "refId": "A",
                "expr": query,
                "legendFormat": legend,
                "datasource": DATASOURCE
            }
        ],
        "fieldConfig": {
            "defaults": {
                "unit": unit
            },
            "overrides": []
        }
    }


panels = [

    panel(
        1,
        "Requests per Second",
        '''
        sum by (endpoint) (
            rate(platform_ai_endpoint_requests_total[2m])
        )
        '''.strip(),
        "{{endpoint}}",
        "reqps"
    ),

    panel(
        2,
        "P95 Latency",
        '''
        1000 * histogram_quantile(
            0.95,
            sum by (endpoint, le) (
                rate(platform_ai_endpoint_duration_seconds_bucket[2m])
            )
        )
        '''.strip(),
        "{{endpoint}}",
        "ms"
    ),

    panel(
        3,
        "Average Latency",
        '''
        1000 *
        sum by (endpoint) (
            rate(platform_ai_endpoint_duration_seconds_sum[2m])
        )
        /
        sum by (endpoint) (
            rate(platform_ai_endpoint_duration_seconds_count[2m])
        )
        '''.strip(),
        "{{endpoint}}",
        "ms"
    ),

    panel(
        4,
        "In-flight Requests",
        "sum by (endpoint) (platform_ai_endpoint_in_flight)",
        "{{endpoint}}"
    ),

    panel(
        5,
        "Reranker Outcomes",
        '''
        sum by (outcome) (
            platform_rerank_outcomes_total
        )
        '''.strip(),
        "{{outcome}}"
    ),

    panel(
        6,
        "RAG Answer Outcomes",
        '''
        sum by (outcome) (
            platform_rag_answers_total
        )
        '''.strip(),
        "{{outcome}}"
    ),

    panel(
        7,
        "Tool Selections",
        '''
        sum by (tool) (
            platform_tool_selections_total
        )
        '''.strip(),
        "{{tool}}"
    ),

    panel(
        8,
        "HTTP Responses by Status",
        '''
        sum by (endpoint, status) (
            platform_ai_endpoint_requests_total
        )
        '''.strip(),
        "{{endpoint}} - {{status}}"
    )

]


dashboard = {
    "uid": "ai-inference-platform",
    "title": "AI Inference Platform",
    "tags": ["AI", "LLM", "RAG", "MLOps"],
    "schemaVersion": 39,
    "version": 1,
    "refresh": "5s",
    "timezone": "browser",
    "time": {
        "from": "now-30m",
        "to": "now"
    },
    "panels": panels
}


output = Path(
    "monitoring/grafana/dashboards/ai-platform.json"
)

output.write_text(
    json.dumps(dashboard, indent=2)
)

print(f"Dashboard created: {output}")