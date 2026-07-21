from loopy_code.permissions import Answer, PermissionRequest, Permissions

WRITE = PermissionRequest("write_file", "a.py")
RUN = PermissionRequest("run_command", "ls")


class ScriptedAsk:
    def __init__(self, *answers: Answer) -> None:
        self.answers = list(answers)
        self.asked: list[PermissionRequest] = []

    def __call__(self, request: PermissionRequest) -> Answer:
        self.asked.append(request)
        return self.answers.pop(0)


def test_yes_and_no_are_asked_every_time() -> None:
    ask = ScriptedAsk(Answer.YES, Answer.NO)
    permissions = Permissions(ask)
    assert permissions.allows(WRITE)
    assert not permissions.allows(WRITE)
    assert ask.asked == [WRITE, WRITE]


def test_always_skips_the_question_for_that_tool_only() -> None:
    ask = ScriptedAsk(Answer.ALWAYS, Answer.NO)
    permissions = Permissions(ask)
    assert permissions.allows(WRITE)
    assert permissions.allows(PermissionRequest("write_file", "b.py"))
    assert not permissions.allows(RUN)
    assert ask.asked == [WRITE, RUN]


def test_auto_approve_never_asks() -> None:
    ask = ScriptedAsk()
    permissions = Permissions(ask, auto_approve=True)
    assert permissions.allows(WRITE)
    assert permissions.allows(RUN)
    assert ask.asked == []
