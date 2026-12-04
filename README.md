# Bias Propagation in LLM Agents

**Where does demographic bias enter an LLM workflow—and do later stages amplify or offset it?**

We study a mortgage-review pipeline that selects financial facts, writes search queries, retrieves lending guidelines, and recommends approval or denial. Using 300 HMDA financial profiles, we hold financial information fixed while varying demographic cues and which stages can see them.

## What we test

- **Where differences arise:** financial-fact selection, query generation, or assessment.
- **How effects combine:** whether individual-stage effects predict the final recommendation gap.
- **Whether mitigation helps:** whether fairness instructions and query filtering reduce disparities or introduce new ones.

Experiments cover GPT-OSS-20B, GPT-OSS-120B, Phi-4, and Llama-3.1-8B, with repeated runs, null/noise controls, and profile-bootstrap uncertainty estimates.

## Main takeaway

The largest highlighted penalties arise at assessment, but upstream queries can change their magnitude. Mitigation is not uniformly beneficial: a fairness instruction reduces some age-related gaps while worsening the public-assistance penalty in Llama.

These are controlled model audits, not evaluations of real lenders or a tool for making lending decisions.

🎥 [Watch the presentation](https://youtu.be/OyB27ary9-g)

## Team:
Kriti Agrawal | Brandon Michaels | Saehee Eom | Aaryan Kadam  
Georgia Institute of Technology | CSE 8803: Deep Learning for Text Data
