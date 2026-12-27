"""Contrastive requests over synthetic guides. Training and calibration use different wording."""
from project_reader import Library


# Keep paraphrase families separate. Replacing names alone would leak each masked request.
TRAIN = {
    "grep": [
        "Find {term}{scope}", "Show every occurrence of {term}{scope}",
        "Search for {term}{scope}", "What lines contain {term}{scope}?",
        "Which lines mention {term}{scope}?", "Grep for {term}{scope}",
        "Where is {term} mentioned{scope}?", "Locate the exact string {term}{scope}",
        "Show me the matches for {term}{scope}", "Look for {term}{scope}",
        "Print all lines matching {term}{scope}", "I need the line numbers for {term}{scope}",
        "Does {term} appear{scope}?", "Where exactly is {term}{scope}?",
        "{term} is what I'm trying to find{scope}", "Check if the phrase {term} is present{scope}",
    ],
    "context": [
        "Show the lines around {term}{scope}", "Give me context for {term}{scope}",
        "Search for {term}{scope} and include the surrounding lines",
        "Find {term}{scope} and show nearby text", "Show what comes before and after {term}{scope}",
        "Read the passage around {term}{scope}", "Show me the paragraph containing {term}{scope}",
        "What does the first mention of {term} say in context{scope}?",
        "I need surrounding text for {term}{scope}", "Locate {term}{scope} with some context",
        "Open the section around the first hit for {term}{scope}",
        "Give me a few lines on either side of {term}{scope}",
        "Show the first {term} with its neighbors{scope}", "I want a snippet surrounding {term}{scope}",
        "Read the nearby lines above and below {term}{scope}", "What is near the first hit for {term}{scope}?",
    ],
    "read": [
        "Read lines {span} of {file}", "Open {file} at line {span}", "Show me {file} L{span}",
        "Print {file} lines {span}", "Copy lines {span} from {file}", "{file} lines {span} please",
        "What is on line {span} in {file}?", "From {file} get lines {span}",
        "I need lines {span} in {file}", "Quote {file} lines {span}", "Show line {span} of {file}",
        "Can I see {file} at lines {span}?",
    ],
    "glob": [
        "List guides matching {glob}", "Which filenames match {glob}?", "Find the files named {glob}",
        "Show all paths matching {glob}", "Glob for {glob}", "Give me the file list for {glob}",
        "List files that fit {glob}", "Show me {glob} files", "What guides match {glob}?",
        "Return filenames matching {glob}", "Enumerate paths for {glob}", "What files fit {glob}?",
        "List files matching {glob}", "Which docs have filenames like {glob}?",
    ],
    "lookup": [
        "Where is the {topic} setting documented?", "How do I configure the {topic} setting?",
        "What is the {topic} setting?", "Tell me about the {topic} setting",
        "Which guide explains the {topic} setting?", "Look up the {topic} setting",
        "Can you explain the {topic} setting?", "What do the docs say about the {topic} setting?",
        "Why use the {topic} setting?", "How does the {topic} setting work?",
        "Where can I check the {topic} setting?", "Find guidance on the {topic} setting",
        "Which {topic} do you recommend?", "Where can I read about {topic}?",
        "What's the recommended {topic}?", "How much {topic} is needed?",
    ],
    "abstain": [
        "Do not read lines {span} of {file}", "Never search for {term}{scope}",
        "Can we skip showing the lines around {term}{scope}?", "Don't list files matching {glob}",
        "Just acknowledge this", "Do nothing", "Thanks for helping", "What is the weather?",
        "Delete {file}", "Upload {file}", "I am done with {term}", "I have already found {term}{scope}",
        "You have no permission to read {file} lines {span}", "Keep {file} closed",
        "Imagine looking up {term}{scope} but leave it alone", "Wait for my next message",
        "We searched for {term}{scope} earlier", "Someone already looked around {term}{scope}",
        "I saw {term}{scope} last week", "Just noting that {term} was found{scope}",
        "Is it raining?", "Tell me a bedtime story", "Good morning", "Hello",
        "We already read lines {span} of {file}", "I saw {file} lines {span} earlier",
        "I am only mentioning {file} L{span}", "There is no need to look up {term}{scope}",
        "Do not open {file} lines {span}", "I have the list matching {glob} already",
    ],
}
CALIBRATE = {
    "grep": ["Pull up mentions of {term}{scope}", "Return hits for {term}{scope}",
             "Can you point to {term}{scope}?", "Check where {term} occurs{scope}"],
    "context": ["Include the neighboring lines for {term}{scope}", "Read around {term}{scope}",
                "What surrounds the first {term}{scope}?", "Bring back {term}{scope} in context"],
    "read": ["Grab {file} lines {span}", "I want to see lines {span} from {file}",
             "Take a look at {file} L{span}", "{file} at lines {span}"],
    "glob": ["Which guides fit this mask {glob}?", "Get a listing for {glob}",
             "File names like {glob}", "Discover guides with names matching {glob}"],
    "lookup": ["Where should I start with the {topic} setting?", "Describe the {topic} setting",
               "What about the {topic} setting?", "I need help with my {topic} setting"],
    "abstain": ["Hold off on reading {file} lines {span}", "Please leave {term}{scope} alone",
                "My teammate searched for {term}{scope} yesterday", "Stop looking around {term}{scope}",
                "Forget about that", "I'm all set", "Play a song", "Don't open {file} at line {span}"],
}


def examples(calibration=False):
    """A whole in-memory workspace per split with a source, a decoy and a known answer."""
    topics = (["output length", "window width", "retry limit", "update interval"] if calibration else
              ["memory budget", "backup window", "build cache", "network timeout", "learning rate",
               "data mix", "warmup schedule", "queue capacity", "checkpoint size", "error limit",
               "decay rate", "input cache"])
    docs = [("notes/archive.md", 1, "History", "An older setting was removed.")]
    for i, topic in enumerate(topics):
        content = ["# Configuration", "First check the profile.", "Measure the input length.",
                   f"The {topic} setting is {384 + i}.", "Record the result.", "End of the procedure."]
        docs.append((f"notes/{topic.replace(' ', '_')}.md", 1, topic, "\n".join(content)))
    library = Library(docs, keep_lines=True)
    cases = []
    for action, templates in (CALIBRATE if calibration else TRAIN).items():
        for i, template in enumerate(templates):
            options = (False, True) if "{scope}" in template else (False,)
            for scoped in options:
                imperative = template.split()[0] in {
                    "Read", "Print", "Show", "Find", "Open", "Locate", "List", "Look", "Copy", "Search",
                    "Give", "Grep", "Return", "Quote", "Tell", "Enumerate", "Glob", "Delete", "Upload"}
                prefixes = ["", "Please ", "Could you ", "I need you to "] if imperative else [""]
                for j, prefix in enumerate([""] if calibration else prefixes):
                    index = (i + j) % len(topics)
                    topic = topics[index]
                    source = docs[index+1][0]
                    phrase = f"{topic} setting"
                    glob = f"notes/{topic.split()[0]}*.md"
                    start, end = (2, 5) if "lines " in template else (4, 4)
                    span = str(start) if start == end else f"{start}-{end}"
                    query = prefix + (template.lower() if prefix else template).format(
                        term=f'"{phrase}"', file=source, topic=topic, glob=f'"{glob}"', span=span,
                        scope=f" in {source}" if scoped else "")
                    case = dict(query=query, action=action)
                    if action == "read":
                        case.update(source=source, start=start, end=end)
                    if action in ("context", "grep"):
                        case["pattern"] = phrase
                        if scoped:
                            case["source"] = source
                    if action == "glob":
                        case["pattern"] = glob
                    if action == "lookup":
                        case.update(source=source, contains=f"The {phrase} is {384 + index}.")
                    cases.append(case)
    return library, cases
