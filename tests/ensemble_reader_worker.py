"""Un « processus de la passerelle » pour tester le lecteur unique des runs d'ensemble : `python -m tests.ensemble_reader_worker <dossier>`.

À chaque ligne reçue sur l'entrée standard, il fait une vérification comme `run_forever` (un `refresh` de PE-AROME, transport simulé,
jamais le réseau) puis écrit `reader` ou `other` et le nombre de requêtes qu'il a envoyées depuis son démarrage. Une carte du run
reste absente : le run n'est jamais fini, le lecteur a donc toujours quelque chose à demander.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from tests.test_ensemble import NOW, FakeAromeWcs, arome_collector


async def main(directory: str) -> None:
    wcs = FakeAromeWcs()
    wcs.broken = {("storm", 30)}
    collector = arome_collector(Path(directory), wcs)
    checks = 0
    for _ in sys.stdin:
        await collector.refresh(NOW + 200 * checks)
        checks += 1
        print("reader" if collector._reader else "other", len(wcs.requests), flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
