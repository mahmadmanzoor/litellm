"""The tokens an answer used, read off any answer shape the router serves, for router-core to count."""

from typing import Final

from pydantic import BaseModel, ConfigDict, NonNegativeInt

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping


class TokensUsed(BaseModel):
    """router-core's ``TokensUsed``."""

    model_config = ConfigDict(frozen=True)

    total: NonNegativeInt


def reply_tokens(reply: object) -> TokensUsed | None:
    """The tokens ``reply`` reports in its ``usage``, an attribute or a key, ``None`` when it reports none."""
    return usage_tokens(_field(reply, "usage"))


def usage_tokens(usage: object) -> TokensUsed | None:
    """The tokens a chat, Responses or Anthropic usage reports, ``None`` when it reports none. Anthropic's
    prompt-cache reads and writes count as input, as its logged usage counts them."""
    fields: Final = as_str_mapping(usage)
    if fields is not None and litellm.AnthropicConfig.is_anthropic_usage_object(fields):
        return usage_tokens(litellm.AnthropicConfig().calculate_usage(usage_object=fields, reasoning_content=None))
    total: Final = _count(usage, "total_tokens") or (
        (_count(usage, "prompt_tokens") or _count(usage, "input_tokens"))
        + (_count(usage, "completion_tokens") or _count(usage, "output_tokens"))
    )
    return TokensUsed(total=total) if total else None


def _count(usage: object, name: str) -> int:
    value: Final = _field(usage, name)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _field(container: object, name: str) -> object:
    fields: Final = as_str_mapping(container)
    return fields.get(name) if fields is not None else getattr(container, name, None)
