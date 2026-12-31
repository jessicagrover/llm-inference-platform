from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


INSUFFICIENT_ANSWER = (
    "Insufficient information in the document."
)


class StructuredAnswer(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    supported: bool

    answer: str = Field(
        min_length=1,
        max_length=2000
    )

    citation_ids: list[int] = Field(
        max_length=5
    )

    @model_validator(mode="after")
    def validate_answer(self):

        if self.supported:

            if not self.citation_ids:
                raise ValueError(
                    "Supported answers require citations"
                )

            if self.answer == INSUFFICIENT_ANSWER:
                raise ValueError(
                    "Inconsistent answer status"
                )

        else:

            if self.citation_ids:
                raise ValueError(
                    "Unsupported answers cannot have citations"
                )

            if self.answer != INSUFFICIENT_ANSWER:
                raise ValueError(
                    "Invalid abstention response"
                )

        if len(set(self.citation_ids)) != len(self.citation_ids):
            raise ValueError("Duplicate citation IDs")

        return self


def parse_structured_answer(
    raw_response: str,
    valid_source_ids: set[int]
) -> StructuredAnswer:

    answer = StructuredAnswer.model_validate_json(
        raw_response
    )

    if not answer.answer.strip():

        raise ValueError("Empty answer")

    if not set(answer.citation_ids).issubset(
        valid_source_ids
    ):

        raise ValueError(
            "Model returned invalid citation IDs"
        )

    return answer
