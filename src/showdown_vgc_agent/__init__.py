"""Use the pinned Champions simulator metadata before constructing Pokémon."""
import json
from pathlib import Path

from showdown_vgc_agent.config import BATTLE_FORMAT

if BATTLE_FORMAT.endswith("regmc"):
    from poke_env.data import GenData

    _path = Path(__file__).parent / "data" / "champions_dex.json"
    if _path.exists():
        _data = json.loads(_path.read_text(encoding="utf-8"))
        _gen = GenData.from_gen(9)
        _gen.moves.update(_data["moves"])
        _gen.pokedex.update(_data["pokedex"])
