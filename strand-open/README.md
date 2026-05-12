# Open Strand 
> ### Make the case for trustworthy multimodal AI

> Every other strand gives you a domain and a dataset. This one gives you a question: **where should multimodal AI be trusted — and how would you prove it?**

Your team chooses the domain. Your team defines the task. The only requirement is that your work demonstrates — with evidence — how a multimodal AI system can be evaluated, explained, or improved so that the people who use it can trust it.

---

## What this strand is for

The open strand is for teams who have a real-world domain in mind that is not covered by the other strands. It is also for teams who want to propose a new benchmark, evaluation tool, or explainability framework that could apply across domains.

You are not constrained to a provided dataset. You can:
- Bring your own data (synthetic or real, subject to appropriate licensing)
- Use any publicly available open dataset
- Work with entirely generated or simulated data

---

## Three starting directions

These are not the only options — they are seeds. Pick one, combine them, or go your own way.

---

### Direction 1 — The Watchdog
*Audit a multimodal AI system for safety, fairness, or failure modes*

Choose a domain where an AI system combines more than one type of data. Build a tool that systematically finds where and how the system fails — when modalities are missing, when a population group is underrepresented, when the model is overconfident.

Example domains to consider: 
- A speech + text emotion classifier that struggles with non-native speakers; 
- An image + metadata property valuation model with neighbourhood bias; 
- A sensor fusion system that degrades when one sensor is obscured.

---

### Direction 2 — The Translator
*Make a multimodal AI system's decisions understandable to a non-technical audience*

Build an explainability layer for an existing multimodal system. Not feature attribution tables for researchers — plain-language explanations for the people the system actually affects.

Example domains to consider:
- A radiology AI that explains to a patient why their scan was flagged; 
- A hiring tool that tells a candidate which parts of their application were weighted;
- A smart home system that explains why it acted as it did.

---

### Direction 3 — The Field Researcher
*Design a benchmark or evaluation toolkit for a new real-world domain*

Identify a real-world application where multimodal AI is being deployed but no good benchmark exists. Design the data schema, the tasks, the metrics, and the governance criteria. You do not need a complete dataset — a well-reasoned benchmark design with a small synthetic proof-of-concept is a strong submission.

Example domains to consider:
- AI monitoring livestock welfare using video + audio + sensor data; 
- Multimodal AI in disaster response triage;
- An evaluation framework for AI reading assistants that combine text and gaze tracking.

---

## What you must produce

Regardless of direction, your submission must include:

1. **A structured output file** (JSON, YAML, or CSV) in the `reference/` folder
2. **Code that runs end-to-end** on your chosen dataset
3. **A 3-paragraph narrative** in `reference/narrative.md` answering:
   - What did you build and for whom?
   - What did you find?
   - What would need to happen before this could be used in a real system?

---

## How the day works

Because this strand is self-directed, your team sets its own milestones. A structure that works well:

| Phase | How long | What you do |
|---|---|---|
| **Define the problem** | 30–45 min | Agree on domain, direction, and task. Write two sentences on what your tool does and who it is for. |
| **Build** | ~3 hours | Prototype on a small dataset or synthetic examples. Get one working output before polishing. |
| **Validate** | ~45 min | Run on at least 20 examples. Does the output make sense? Show it to someone outside the team. |
| **Package** | ~30 min | Fill in the submission form, write the narrative, clean up the reference folder. |
| **Demo** | 5 min | Explain the domain, show one output, state what you learned. |

---

## Judging criteria

| Criterion | What it means |
|---|---|
| **Real-world relevance** | Is this a domain where trustworthy multimodal AI genuinely matters? Would someone in that domain find this useful? |
| **Evidence quality** | Does your output demonstrate something concrete — a failure found, an explanation generated, a benchmark designed with clear rationale? |
| **Transferability** | Could another team pick this up and apply it to a different dataset or domain? |

Judges will ask: *Who is this for? What did you actually find? What would a real deployment need?*

---

## Quick start

```bash
pip install -r requirements.txt
# Add your domain-specific packages to requirements.txt
jupyter notebook
```

Or work directly in **Google Colab** — no installation needed.

Fill in [OMAIB_PATHWAY_PAGE.md](OMAIB_PATHWAY_PAGE.md) before the judging session. Your outputs go in the `reference/` folder.
