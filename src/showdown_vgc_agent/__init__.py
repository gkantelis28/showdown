"""Use the pinned Champions simulator metadata before constructing Pokémon."""
import json

from showdown_vgc_agent.config import DEX_PATH

if DEX_PATH is not None:
    from poke_env.data import GenData

    _data = json.loads(DEX_PATH.read_text(encoding="utf-8"))
    _gen = GenData.from_gen(9)
    _gen.moves.update(_data["moves"])
    _gen.pokedex.update(_data["pokedex"])
