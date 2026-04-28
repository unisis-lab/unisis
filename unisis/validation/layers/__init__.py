"""
Four-layer validation benchmark model (research + engineering).

1. **Ontology** — hazard kinds (`unisis.validation.ontology`).
2. **Catalog** — indexed existing bundles for filtered deduplication (`unisis.validation.task_catalog`).
3. **Sub-templates** — reusable patterns (`unisis.validation.subtemplate_registry` + `subtemplates/*.yaml`).
4. **YAML execution** — `unisis.validation.spec` / `load_bundle` / `ValidationEngine` (unchanged contract).

The **agent** (`unisis.validation.agent`) orchestrates layers 1–3 to emit layer-4 YAML.
"""

from unisis.validation import ontology
from unisis.validation import subtemplate_registry
from unisis.validation import task_catalog

__all__ = ["ontology", "task_catalog", "subtemplate_registry"]
