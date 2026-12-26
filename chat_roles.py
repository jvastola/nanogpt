"""Token roles for supervision and reporting, including separate trace and control labels."""

import numpy as np

import prepare as P


NAMES = ("control", "user", "answer", "call", "result", "trace", "other")
CONTROL, USER, ANSWER, CALL, RESULT, TRACE, OTHER = range(len(NAMES))


def classify(ids, tok):
    """Label a flat document stream using bounded scratch and carrying state across chunks.

    'answer' means text outside explicit call and thought spans. It includes whitespace
    and assistant commentary. It is not evidence of a useful or correct answer.
    """
    tags = {P.USER: USER, P.ASSISTANT: ANSWER, P.THINK: TRACE, P.END_THINK: ANSWER,
            P.TOOL_CALL: CALL, P.END_TOOL_CALL: ANSWER, P.TOOL: RESULT,
            P.ULTRA: TRACE, P.END: OTHER, P.EOT: OTHER, P.FILE: OTHER, P.COMMIT: OTHER}
    lut = np.full(65536, -1, dtype=np.int8)
    for tag, label in tags.items():
        token = tok.token_to_id(tag)
        if token is not None:
            lut[token] = label
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError("expected a flat token stream")
    result = np.empty(len(ids), dtype=np.uint8)
    previous = OTHER
    for first in range(0, len(ids), 1 << 20):
        state = lut[ids[first:first + (1 << 20)]]
        marker = state >= 0
        index = np.maximum.accumulate(np.where(marker, np.arange(len(state), dtype=np.int32), -1))
        labels = np.where(index >= 0, state[index], previous)
        previous = labels[-1]
        labels[marker] = CONTROL
        result[first:first + len(labels)] = labels
    return result
