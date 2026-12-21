from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from packages.prompts.contracts import PromptTrial
from packages.retrieval.contracts import SearchOptions


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


PromptChoice = Literal["active"] | UUID


class ChatPrompts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system: PromptChoice | None = None
    document: PromptChoice | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    messages: list[Message] = Field(min_length=1, max_length=24)
    model: str | None = Field(default=None, min_length=1, max_length=250)
    temperature: float = Field(default=0.3, ge=0, le=2)
    max_tokens: int = Field(default=256, ge=16, le=2048)
    retrieval: SearchOptions | None = None
    prompt_trial: PromptTrial | None = None
    prompts: ChatPrompts | None = None
    cache: StrictBool = False
    governance: StrictBool = True

    @model_validator(mode="after")
    def check_conversation(self):
        if self.messages[-1].role != "user" or sum(len(message.content) for message in self.messages) > 16000:
            raise ValueError("Submit a user message with at most 16,000 total conversation characters.")
        if self.retrieval is not None and len(self.messages[-1].content) > 1200:
            raise ValueError("Document questions are limited to 1,200 characters.")
        if self.prompts is not None:
            if self.prompt_trial is not None:
                raise ValueError("Use either workbench prompt selections or a prompt trial.")
            if self.retrieval is not None and self.prompts.system is None:
                raise ValueError("Select a system prompt to use documents.")
            if self.retrieval is None and self.prompts.document is not None:
                raise ValueError("Enable documents to use a document role prompt.")
        return self


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None