# Climate-Driven Cascading Failure Risk in Electricity Transmission Networks

**DAFNI Fellowship 2026–2027 · Dr Yitian Dai, The University of Manchester**

Website: **https://yitiandai.github.io/dafni-fellowship/**

This Fellowship brings weather-driven vulnerability assessment and sequential cascading failure simulation onto the [DAFNI](https://www.dafni.ac.uk/team/yitian-dai/) platform, so that resilience evidence for the GB transmission system can be reproduced, examined and reused. It couples windstorm hazard fields with an open GB transmission network model and protection logic, maps where climate-driven outage risk concentrates, and shares the resulting workflows with network operators, planners and other DAFNI users. A stakeholder workshop, "Future Energy Network Resilience Under Climate Stress", co-organised with the [Supergen Energy Networks Hub](https://supergenen.org/), will be held at the University of Bristol (G.13, Fry Building) on the afternoon of 22 March 2027, 13:00 to 17:00, the day before the Hub's [Risk and Resilience Day](https://www.riskday.co.uk/). It brings together those who produce weather and climate evidence and those who plan and operate electricity networks. Registration opens on 1 February 2027 through the Risk Day site; the programme and outputs are on the website.

Partners: [DAFNI](https://www.dafni.ac.uk/) · [UK Research and Innovation](https://www.ukri.org/) · [The University of Manchester](https://www.se.manchester.ac.uk/research/power-systems/) · [Supergen Energy Networks Hub](https://supergenen.org/)

---

This repository holds the source of the Fellowship website (`index.html` and `assets/`), served by GitHub Pages from `main`, and the DAFNI demonstrator in [`demonstrator/`](demonstrator/): GB transmission network cases (PyPSA-GB) for Storm Arwen (2021) and Storm Eunice (2022), the wind damage and DC cascading failure models, figure scripts, results and the DAFNI packaging (`demonstrator/dafni/`). The three DAFNI model images are built by GitHub Actions (`.github/workflows/dafni-images.yml`).
