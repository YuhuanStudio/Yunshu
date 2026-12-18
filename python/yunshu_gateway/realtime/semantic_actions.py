"""Translate decoded ATD events into Realtime session actions.

The caller performs the actions on its ordered session lane. This translator
is model-independent and does not itself generate or emit protocol events.
"""

from dataclasses import dataclass

from yunshu_engine.turn_detect.decode_chain import (
    BG_SPEAK,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
)


@dataclass
class SemanticActions:
    speaking: bool = False
    draft: bool = False

    def reset(self) -> None:
        self.speaking = False
        self.draft = False

    def step(
        self,
        token: str,
        rule: str | None,
        *,
        playing: bool,
        create_response: bool = True,
    ) -> tuple[str, ...]:
        actions: list[str] = []
        recovered = token == BG_SPEAK and rule == "resumed_on_no_turn_as_speak"
        start = (
            token == EV_TAKEN or recovered or (token == EV_BACKCHANNEL and not playing)
        )
        if start and not self.speaking:
            self.speaking = True
            actions.extend(("speech_started", "interrupt"))
        if token == EV_EAGER:
            if not self.speaking:
                self.speaking = True
                actions.extend(("speech_started", "interrupt"))
            if create_response and not self.draft:
                self.draft = True
                actions.append("start_draft")
        elif token == EV_RESUMED and self.draft:
            self.draft = False
            actions.append("drop_draft")
        elif token == EV_TURN_END:
            if self.speaking:
                actions.extend(("speech_stopped", "commit"))
                if self.draft:
                    actions.append("release_draft" if create_response else "drop_draft")
                elif create_response:
                    actions.append("generate")
            self.speaking = False
            self.draft = False
        return tuple(actions)
