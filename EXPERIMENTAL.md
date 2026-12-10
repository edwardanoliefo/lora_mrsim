# Experimental receiver model

```python
from lora_mrsim.experimental import CharacterizedRFM95
r = CharacterizedRFM95("profiles/RFM95_A_experimental_v130.json")
print(r.prediction(-115, -110, sf=7, bw_hz=250000, payload_bytes=16))
```

This opt-in empirical model represents one characterized receiver, not a universal silicon model. Scope: nominal 868 MHz, CR4/5, SF7–12, bandwidths 62.5–500 kHz and payloads 2–64 bytes; combinations were not fully crossed. Effective floors are not physical noise figures. Absolute power uncertainty is not established. Campaign holdouts do not establish inter-device transferability. The new model does not uniformly outperform the legacy model. Raw records and internal regression results are not distributed. Fitted profiles are included as software parameters; confirm permission to publish these derived parameters before release.
