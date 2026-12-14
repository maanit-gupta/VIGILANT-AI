---
description: Do the next unmarked task in ROADMAP.md and mark it
---
Read ROADMAP.md, follow its "Agent protocol" section exactly.

1. Find the first task line (`- [ ] T...`) with no `::DONE::` or `::BLOCKED::` marker.
2. Do only that task, end to end. Run relevant tests/builds if they exist.
3. Append ` ::DONE::` to that line, or ` ::BLOCKED:: <one-line reason>` if it can't be finished.
4. If every task in that phase is now `::DONE::`, append ` ::COMPLETED::` to the phase heading.
5. Give a 2–3 line summary, then make the very last output line exactly the marker you wrote.
