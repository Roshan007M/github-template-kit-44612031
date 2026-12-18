# Prompt 02: Technical Research Assistant

## Objective
Turn a broad technical topic into a concise, structured research brief for an undergraduate engineering student.

## Before
`Tell me about Edge AI.`

## After
```text
ROLE: You are a technical research assistant for an undergraduate computer science student.
TASK: Explain Edge AI in a research brief.
CONTEXT: The reader knows basic AI and machine learning but is new to edge computing.
COVER:
1. Define Edge AI in plain language.
2. Explain how inference runs on edge devices.
3. Compare edge and cloud processing.
4. Give three realistic applications.
5. Explain benefits and limitations, including latency, privacy, power and device constraints.
6. Separate established facts from examples or forecasts.
7. Do not invent statistics, citations or named research papers.
OUTPUT: Headings, one comparison table and a short conclusion; under 600 words.
TONE: Clear, neutral and student-friendly.
```

## Sample AI output
Edge AI means running an AI model on or near the device that collects data, rather than sending every request to a distant cloud server. Examples include a camera detecting objects locally, a machine monitoring vibration on a factory floor, and a wearable device classifying activity.

| Aspect | Edge processing | Cloud processing |
|---|---|---|
| Response time | Can be low because processing is nearby | Depends on network and server latency |
| Connectivity | Some tasks can work offline | Usually requires a network |
| Privacy | Raw data may remain on-device | Data may need to be transmitted |
| Compute | Limited by device hardware and power | Can use larger computing resources |

Benefits can include faster local responses, reduced network traffic and operation during limited connectivity. Limitations include memory, battery, thermal and compute constraints, plus the need to secure and update deployed models.

**Conclusion:** Edge AI is useful when local response, connectivity or data-handling requirements matter. The best design depends on the task and device capability.

## Self-evaluation
**9/10.** The improved prompt defines audience, scope, comparison criteria, length and rules against invented sources. This is a self-assessment, not an external benchmark.

## What improved
The original prompt did not define depth or output. The revised prompt specifies the reader, topics, structure and uncertainty handling.

## Verification
Add and verify authoritative references before using this as a formal research submission.
