import json
import math
import operator

from typing import Literal
from uuid import UUID

from fastapi import (
    APIRouter,
    HTTPException,
    Request
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)

from app.rag.pipeline import retrieve_context
from app.metrics import TOOL_SELECTIONS


router = APIRouter(tags=["Tools"])


class ToolRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=1000
    )

    document_id: UUID | None = None


class ToolDecision(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    tool: Literal[
        "calculator",
        "document_search",
        "none"
    ]

    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide"
    ] | None

    left: float | None
    right: float | None
    search_query: str | None

    @model_validator(mode="after")
    def validate_arguments(self):

        if self.tool == "calculator":

            if (
                self.left is None
                or self.right is None
                or self.operation is None
                or self.search_query is not None
            ):
                raise ValueError(
                    "Invalid calculator arguments"
                )

            for value in [self.left, self.right]:

                if not math.isfinite(value):
                    raise ValueError("Invalid number")

                if abs(value) > 1e12:
                    raise ValueError("Number too large")

        elif self.tool == "document_search":

            if (
                not self.search_query
                or not self.search_query.strip()
                or len(self.search_query) > 1000
            ):
                raise ValueError("Invalid search query")

            if any(
                value is not None
                for value in [
                    self.left,
                    self.right,
                    self.operation
                ]
            ):
                raise ValueError("Unexpected calculator arguments")

        else:

            if any(
                value is not None
                for value in [
                    self.left,
                    self.right,
                    self.operation,
                    self.search_query
                ]
            ):
                raise ValueError("Unexpected tool arguments")

        return self


OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv
}


@router.post("/tools/query")
async def tool_query(
    payload: ToolRequest,
    request: Request
):

    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    prompt = f"""
Select one tool to handle the user's question.

Available tools:

1. calculator:
   Use for arithmetic calculations.
   Select add, subtract, multiply or divide.
   Supply left and right operands.

2. document_search:
   Use to search the supplied document.
   Supply a search_query.
   Only select this tool if a document is available.

3. none:
   Use if neither tool is appropriate.

Document available:
{json.dumps(payload.document_id is not None)}

Use null for all unused arguments.
Do not invent missing arguments.

Return JSON matching this schema:
{json.dumps(ToolDecision.model_json_schema())}

User question:
{json.dumps(question)}
"""

    def validate_decision(raw_response):

        decision = ToolDecision.model_validate_json(
            raw_response
        )

        if (
            decision.tool == "document_search"
            and payload.document_id is None
        ):
            raise ValueError("Document ID required")

        return decision

    result = await request.app.state.generate_with_cache(
        prompt=prompt,
        redis_client=request.app.state.redis,
        cache_namespace="tools:v1",
        response_schema=ToolDecision.model_json_schema(),
        response_validator=validate_decision
    )

    decision = validate_decision(result.response)

    TOOL_SELECTIONS.labels(
        tool=decision.tool
    ).inc()

    tool_result = None

    if decision.tool == "calculator":

        if (
            decision.operation == "divide"
            and decision.right == 0
        ):
            raise HTTPException(
                status_code=422,
                detail="Cannot divide by zero"
            )

        function = OPERATIONS[decision.operation]

        value = function(
            decision.left,
            decision.right
        )

        if not math.isfinite(value):
            raise HTTPException(
                status_code=422,
                detail="Invalid calculation result"
            )

        tool_result = {
            "value": value
        }

    elif decision.tool == "document_search":

        matches = await retrieve_context(
            question=decision.search_query,
            document_id=str(payload.document_id),
            top_k=3,
            use_reranker=True,
            min_score=0.40
        )

        tool_result = {
            "matches": matches
        }

    return {
        "question": question,
        "selected_tool": decision.tool,
        "arguments": decision.model_dump(
            exclude={"tool"},
            exclude_none=True
        ),
        "tool_result": tool_result,
        "model": result.model,
        "provider": result.provider,
        "decision_cache_hit": result.cache_hit
    }