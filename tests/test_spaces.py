import copy

import numpy as np
import pytest
from poke_env.battle.pokemon_type import PokemonType
from poke_env.data import GenData
from poke_env.data.normalize import to_id_str

from pokemon_codesign_env.configs import (
    AttributeMode,
    FormatConfig,
    ItemMode,
    SelectionMode,
    TeamSearchConfig,
)
from pokemon_codesign_env.spaces import (
    Categorical,
    ChoiceSet,
    IntegerParam,
    StatAllocation,
    TeamDesignSpace,
    species_are_trackable,
)
from pokemon_codesign_env.showdown import get_parameter_values
from pokemon_codesign_env.team_designer import TeamDesigner

STATS = ("hp", "atk", "def", "spa", "spd", "spe")


@pytest.fixture(scope="module")
def gen4_space():
    """A species-and-nature design space over a format without tera types."""
    format_config = FormatConfig.from_showdown("gen4customgame")
    search_config = TeamSearchConfig(
        format=format_config, team_size=6, species=SelectionMode.OPTIMIZED, natures=AttributeMode.OPTIMIZED
    )
    return TeamDesignSpace(search_config, seed=0)


@pytest.fixture(scope="module")
def gen9_space():
    """A design space exercising every parameter type, including tera types."""
    format_config = FormatConfig.from_showdown("gen9ou")
    search_config = TeamSearchConfig(
        format=format_config, team_size=3, species=SelectionMode.OPTIMIZED, natures=AttributeMode.OPTIMIZED,
        evs=SelectionMode.OPTIMIZED, ivs=AttributeMode.OPTIMIZED, moves=SelectionMode.OPTIMIZED,
        items=ItemMode.OPTIMIZED, abilities=AttributeMode.OPTIMIZED, happiness=AttributeMode.OPTIMIZED,
        gender=SelectionMode.OPTIMIZED, tera_types=AttributeMode.OPTIMIZED,
    )
    return TeamDesignSpace(search_config, seed=0)


class TestCategorical:
    def test_sample_is_contained_and_round_trips(self):
        space = Categorical(["Adamant", "Bold", None], seed=0)
        for _ in range(10):
            value = space.sample()
            assert space.contains(value)
            assert space.from_index(space.to_index(value)) == value

    def test_none_is_a_usable_value(self):
        # Showdown reports "no item" as None, so it must be a first-class member.
        assert Categorical([None, "Leftovers"]).contains(None)

    def test_rejects_non_members_and_unhashable_values(self):
        space = Categorical(["Adamant"])
        assert not space.contains("Jolly")
        assert not space.contains(["Adamant"])
        with pytest.raises(ValueError):
            space.to_index("Jolly")

    def test_from_index_rejects_out_of_range_indices(self):
        """An index that names no value must not be wrapped into one."""
        space = Categorical(["a", "b"])
        assert space.from_index([1]) == "b"
        with pytest.raises(ValueError, match="does not name a value"):
            space.from_index([5])

    def test_empty_space_is_rejected(self):
        with pytest.raises(ValueError):
            Categorical([])


class TestIntegerParam:
    def test_sample_yields_exact_python_int(self):
        # TeamDesigner validates with `type(value) is not int`, so NumPy scalars are rejected.
        value = IntegerParam(0, 255, seed=0).sample()
        assert type(value) is int

    def test_bounds_and_round_trip(self):
        space = IntegerParam(0, 255)
        assert space.contains(0) and space.contains(255)
        assert not space.contains(-1) and not space.contains(256)
        assert not space.contains(np.int64(5))
        assert space.from_index(space.to_index(200)) == 200


class TestChoiceSet:
    def test_sample_is_contained(self):
        space = ChoiceSet([f"move{index}" for index in range(20)], 1, 4, seed=0)
        for _ in range(10):
            value = space.sample()
            assert space.contains(value)
            assert len(value) == 4

    def test_round_trip_survives_short_selections(self):
        space = ChoiceSet(["a", "b", "c", "d", "e"], 1, 4)
        for value in (["a"], ["a", "c"], ["a", "b", "c", "d"]):
            assert space.from_index(space.to_index(value)) == value

    def test_rejects_duplicates_and_oversized_selections(self):
        space = ChoiceSet(["a", "b", "c"], 1, 2)
        assert not space.contains(["a", "a"])
        assert not space.contains(["a", "b", "c"])
        assert not space.contains([])
        assert not space.contains("a")

    def test_repeats_are_read_as_padding(self):
        """to_index pads a short selection by repeating its last choice."""
        space = ChoiceSet(["a", "b", "c"], 1, 3)
        assert space.from_index([0, 1, 1]) == ["a", "b"]

    def test_from_index_rejects_a_selection_below_the_minimum(self):
        space = ChoiceSet(["a", "b", "c"], 2, 3)
        with pytest.raises(ValueError, match="fewer than the minimum"):
            space.from_index([0, 0, 0])

    def test_from_index_rejects_out_of_range_indices(self):
        space = ChoiceSet(["a", "b", "c"], 1, 3)
        with pytest.raises(ValueError, match="does not name a value"):
            space.from_index([0, 1, 9])

    def test_narrower_than_max_size_is_allowed(self):
        space = ChoiceSet(["a", "b"], 1, 4)
        assert space.contains(space.sample())


class TestStatAllocation:
    def test_sample_is_contained_and_uses_python_ints(self):
        space = StatAllocation(STATS, 0, 255, 510, seed=0)
        for _ in range(10):
            value = space.sample()
            assert space.contains(value)
            assert all(type(entry) is int for entry in value.values())

    def test_enforces_budget_and_per_stat_cap_together(self):
        space = StatAllocation(STATS, 0, 255, 510)
        assert space.contains({"hp": 255, "atk": 255, "def": 0, "spa": 0, "spd": 0, "spe": 0})
        assert not space.contains({"hp": 255, "atk": 255, "def": 1, "spa": 0, "spd": 0, "spe": 0})
        assert not space.contains({stat: 255 for stat in STATS})
        assert not space.contains({"hp": 256, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0})

    def test_rejects_wrong_keys_and_numpy_scalars(self):
        space = StatAllocation(STATS, 0, 255, 510)
        assert not space.contains({"hp": 4})
        assert not space.contains({**{stat: 0 for stat in STATS}, "hp": np.int64(4)})

    def test_from_index_rejects_an_allocation_over_the_budget(self):
        """Every index is inside the per-stat range, but their sum names no allocation."""
        space = StatAllocation(STATS, 0, 255, 510)
        with pytest.raises(ValueError, match="over the budget"):
            space.from_index([255] * 6)

    def test_round_trip_is_exact(self):
        space = StatAllocation(STATS, 0, 255, 510)
        value = {"hp": 252, "atk": 0, "def": 4, "spa": 252, "spd": 2, "spe": 0}
        assert space.from_index(space.to_index(value)) == value


class TestTrackability:
    def test_base_forme_pairs_are_untrackable(self):
        # Showdown accepts this team, but poke-env cannot tell the two Pokemon apart.
        assert not species_are_trackable(("Abomasnow", "Abomasnow-Mega"), 7)

    def test_distinct_species_are_trackable(self):
        assert species_are_trackable(("Abomasnow", "Alcremie"), 7)

    def test_exact_duplicates_are_untrackable(self):
        assert not species_are_trackable(("Pikachu", "Pikachu"), 4)


class TestTeamDesignSpace:
    def test_sample_is_always_a_member(self, gen9_space):
        for _ in range(10):
            assert gen9_space.contains(gen9_space.sample())

    def test_round_trip_is_exact(self, gen9_space):
        for _ in range(10):
            embodiment = gen9_space.sample()
            assert gen9_space.from_index(gen9_space.to_index(embodiment)) == embodiment

    def test_index_of_a_member_lies_in_flat_space(self, gen9_space):
        assert gen9_space.flat_space.contains(gen9_space.to_index(gen9_space.sample()))

    @pytest.mark.parametrize("point", ["random", "zeros", "maximum"])
    def test_flat_points_that_name_no_design_are_rejected(self, gen9_space, point):
        """flat_space is a box and the design space is a strict subset of it.

        A box cannot say that EVs share a budget, that species must be distinguishable, or that a
        move must come from the pool of the species beside it, so most points name no design. They
        must be reported rather than adjusted into a design nobody proposed.
        """
        width = len(gen9_space.flat_space.nvec)
        indices = {
            "random": gen9_space.flat_space.sample(),
            "zeros": np.zeros(width, dtype=np.int64),
            "maximum": gen9_space.flat_space.nvec - 1,
        }[point]
        with pytest.raises(ValueError):
            gen9_space.from_index(indices)

    def test_decoding_never_silently_alters_a_design(self, gen9_space):
        """Whatever comes back from from_index re-encodes to exactly the point given."""
        for _ in range(20):
            embodiment = gen9_space.sample()
            point = gen9_space.to_index(embodiment)
            assert np.array_equal(gen9_space.to_index(gen9_space.from_index(point)), point)

    def test_from_index_rejects_the_wrong_width(self, gen9_space):
        with pytest.raises(ValueError):
            gen9_space.from_index(np.zeros(3, dtype=np.int64))

    def test_to_index_rejects_a_non_member(self, gen9_space):
        embodiment = gen9_space.sample()
        embodiment["pokemon_1"]["species"] = embodiment["pokemon_0"]["species"]
        with pytest.raises(ValueError):
            gen9_space.to_index(embodiment)

    def test_duplicate_species_are_rejected(self, gen9_space):
        embodiment = gen9_space.sample()
        embodiment["pokemon_1"]["species"] = embodiment["pokemon_0"]["species"]
        assert not gen9_space.contains(embodiment)

    def test_species_dependent_values_are_rejected(self, gen9_space):
        embodiment = gen9_space.sample()
        species = embodiment["pokemon_0"]["species"]
        legal = set(gen9_space.legal_values("ability", species))
        illegal = next(value for value in gen9_space.spaces["pokemon_0"]["ability"].values if value not in legal)
        embodiment["pokemon_0"]["ability"] = illegal
        assert not gen9_space.contains(embodiment)

    def test_union_leaf_still_accepts_the_illegal_value(self, gen9_space):
        """The species restriction lives on the container, not the leaf."""
        embodiment = gen9_space.sample()
        species = embodiment["pokemon_0"]["species"]
        legal = set(gen9_space.legal_values("ability", species))
        illegal = next(value for value in gen9_space.spaces["pokemon_0"]["ability"].values if value not in legal)
        assert gen9_space.spaces["pokemon_0"]["ability"].contains(illegal)

    def test_structural_mismatches_are_rejected(self, gen9_space):
        embodiment = gen9_space.sample()
        assert not gen9_space.contains({})
        assert not gen9_space.contains([embodiment])
        missing = copy.deepcopy(embodiment)
        del missing["pokemon_0"]["nature"]
        assert not gen9_space.contains(missing)
        extra = copy.deepcopy(embodiment)
        extra["pokemon_0"]["unexpected"] = 1
        assert not gen9_space.contains(extra)

    def test_every_offered_species_can_be_used(self):
        """The props of Pokestar Studios, which learn no move, were never obtainable: Generation 5 does not offer them"""
        format_config = FormatConfig.from_showdown("gen5customgame")
        space = TeamDesignSpace(TeamSearchConfig(format=format_config, team_size=2, species=SelectionMode.OPTIMIZED), seed=0)
        values = space.spaces["pokemon_0"]["species"].values
        assert all(space.species_is_compilable(species) for species in values)
        assert not [species for species in values if species.startswith("Pokestar")]
        embodiment = space.sample()
        embodiment["pokemon_0"]["species"] = "Pokestar Giant"
        assert not space.contains(embodiment)

    def test_codec_order_is_numeric_not_alphabetical(self):
        """gymnasium.spaces.Dict sorts pokemon_10 before pokemon_2; the codec must not."""
        format_config = FormatConfig.from_showdown("gen4customgame")
        search_config = TeamSearchConfig(format=format_config, team_size=12, species=SelectionMode.OPTIMIZED)
        space = TeamDesignSpace(search_config, seed=0)
        assert space.pokemon_keys[:3] == ("pokemon_0", "pokemon_1", "pokemon_2")
        assert tuple(space.spaces)[:3] == ("pokemon_0", "pokemon_1", "pokemon_10")
        embodiment = space.sample()
        assert space.from_index(space.to_index(embodiment)) == embodiment

    def test_seeding_is_reproducible(self):
        format_config = FormatConfig.from_showdown("gen4customgame")
        search_config = TeamSearchConfig(format=format_config, team_size=3, species=SelectionMode.OPTIMIZED)
        assert TeamDesignSpace(search_config, seed=5).sample() == TeamDesignSpace(search_config, seed=5).sample()


class TestGenerationRestriction:
    """Every species must belong to the format's own generation.

    A Custom Game strips the tier rules that normally ban future Pokemon, so [Gen 4] Custom Game
    would otherwise offer Alcremie. poke-env also looks each species up in the battle generation's
    pokedex and raises a KeyError from inside its message handler when it is missing, which stalls
    the battle without surfacing an error.
    """

    @pytest.mark.parametrize("format_id", ["gen4customgame", "gen4ou", "gen6ou", "gen9ou"])
    def test_every_species_exists_in_poke_envs_pokedex(self, format_id):
        format_config = FormatConfig.from_showdown(format_id)
        search_config = TeamSearchConfig(format=format_config, team_size=2, species=SelectionMode.OPTIMIZED)
        space = TeamDesignSpace(search_config, seed=0)
        pokedex = GenData.from_gen(format_config.generation).pokedex
        missing = [
            species for species in space.spaces["pokemon_0"]["species"].values
            if to_id_str(species) not in pokedex
        ]
        assert missing == []

    def test_a_custom_game_does_not_offer_future_pokemon(self):
        format_config = FormatConfig.from_showdown("gen4customgame")
        search_config = TeamSearchConfig(format=format_config, team_size=2, species=SelectionMode.OPTIMIZED)
        space = TeamDesignSpace(search_config, seed=0)
        values = space.spaces["pokemon_0"]["species"].values
        assert "Tapu Bulu" not in values      # Generation 7
        assert "Alcremie" not in values       # Generation 8
        assert "Garchomp" in values           # Generation 4

    def test_random_species_are_also_restricted(self):
        """TeamDesigner samples species from the same catalog, so both paths are covered."""
        format_config = FormatConfig.from_showdown("gen4customgame")
        designer = TeamDesigner(TeamSearchConfig(format=format_config, team_size=6), validate_teams=False)
        pokedex = GenData.from_gen(4).pokedex
        for _ in range(10):
            observations = designer.sample_observations()
            for values in observations.values():
                assert to_id_str(values["species"]) in pokedex


class TestCatalogLegality:
    """The catalog may only offer parameters a team can actually be built from."""

    def test_battle_only_formes_are_not_offered(self):
        """Swampert-Mega transforms in-battle; a team fields Swampert holding the stone."""
        format_config = FormatConfig.from_showdown("gen6ou")
        search_config = TeamSearchConfig(format=format_config, team_size=2, species=SelectionMode.OPTIMIZED)
        values = TeamDesignSpace(search_config, seed=0).spaces["pokemon_0"]["species"].values
        assert [species for species in values if "-Mega" in species or "-Primal" in species] == []
        assert "Swampert" in values

    def test_clause_banned_moves_are_not_offered(self):
        """OHKO and Sleep Moves Clause reject these from onValidateSet, not from a banlist."""
        format_config = FormatConfig.from_showdown("gen9ou")
        moves = get_parameter_values("gen9ou", "moves", format_config.showdown_path)
        for banned in ("Fissure", "Sheer Cold", "Sleep Powder", "Spore"):
            assert banned not in moves
        for legal in ("Earthquake", "Thunderbolt"):
            assert legal in moves

    def test_moves_are_transfer_legal(self):
        """getFullLearnset reports moves that cannot legally transfer into this generation."""
        format_config = FormatConfig.from_showdown("gen9ou")
        moves = get_parameter_values("gen9ou", "moves", format_config.showdown_path, "Tentacruel")
        assert "Brine" not in moves

    @pytest.mark.parametrize("format_id", ["gen4customgame", "gen6customgame", "gen8customgame", "gen9customgame"])
    def test_species_types_are_representable_by_poke_env(self, format_id):
        """poke-env calls PokemonType.from_name on every type it reads out of the pokedex.

        A type it has no member for raises a KeyError from inside its battle-message handler, so
        the battle stops progressing rather than failing, and the environment only reports it much
        later as a reset that timed out. MissingNo. is typed Bird and did exactly this.
        """
        format_config = FormatConfig.from_showdown(format_id)
        search_config = TeamSearchConfig(format=format_config, team_size=2, species=SelectionMode.OPTIMIZED)
        space = TeamDesignSpace(search_config, seed=0)
        pokedex = GenData.from_gen(format_config.generation).pokedex
        for species in space.spaces["pokemon_0"]["species"].values:
            for pokemon_type in pokedex[to_id_str(species)]["types"]:
                PokemonType.from_name(pokemon_type)

    def test_invented_species_are_not_offered(self):
        """A Custom Game strips the rules that normally exclude Showdown's fan-made CAP entries
        and its glitch species, neither of which is a Pokemon this benchmark designs with."""
        format_config = FormatConfig.from_showdown("gen4customgame")
        search_config = TeamSearchConfig(format=format_config, team_size=2, species=SelectionMode.OPTIMIZED)
        values = TeamDesignSpace(search_config, seed=0).spaces["pokemon_0"]["species"].values
        assert "MissingNo." not in values     # Custom
        assert "Voodoom" not in values        # CAP
        assert "Pyroak" not in values         # CAP
        assert "Garchomp" in values

    def test_species_that_the_game_dropped_are_seen_but_not_offered(self):
        """A trainer of an older League may bring Caterpie to a Generation 9 battle, so the observation keeps a number for it"""
        format_config = FormatConfig.from_showdown("gen9customgame")
        search_config = TeamSearchConfig(format=format_config, team_size=2, species=SelectionMode.OPTIMIZED)
        values = TeamDesignSpace(search_config, seed=0).spaces["pokemon_0"]["species"].values
        seen = get_parameter_values("gen9customgame", "seen_species", format_config.showdown_path)
        assert "Great Tusk" in values and "Great Tusk" in seen
        assert "Caterpie" not in values and "Caterpie" in seen


class TestTeamDesignerRetries:
    def test_retrying_absorbs_incompatible_move_draws(self):
        """Move pairs can be individually legal but not learnable together, which no per-move
        catalog can express, so the randomly resolved attributes are drawn again."""
        format_config = FormatConfig.from_showdown("gen6ou")
        search_config = TeamSearchConfig(
            format=format_config, team_size=6, species=SelectionMode.OPTIMIZED, natures=AttributeMode.OPTIMIZED
        )
        space = TeamDesignSpace(search_config, seed=0)
        for _ in range(5):
            designer = TeamDesigner(search_config, validate_teams=True, max_attempts=10)
            designer.set_optimizable_parameter_values(space.sample())
            designer.yield_team()

    def test_max_attempts_must_be_positive(self):
        format_config = FormatConfig.from_showdown("gen4customgame")
        with pytest.raises(ValueError, match="max_attempts must be at least one"):
            TeamDesigner(TeamSearchConfig(format=format_config, team_size=2), max_attempts=0)

    def test_default_is_a_single_attempt(self):
        format_config = FormatConfig.from_showdown("gen4customgame")
        assert TeamDesigner(TeamSearchConfig(format=format_config, team_size=2)).max_attempts == 1


class TestDesignerIntegration:
    def test_team_designer_accepts_a_sampled_embodiment(self, gen9_space):
        designer = TeamDesigner(gen9_space.search_config, validate_teams=False)
        designer.set_optimizable_parameter_values(gen9_space.sample())

    def test_sampled_embodiments_compile_to_showdown_valid_teams(self, gen4_space):
        """Every sample must survive Showdown's own team validator."""
        for _ in range(5):
            designer = TeamDesigner(gen4_space.search_config, validate_teams=True)
            designer.set_optimizable_parameter_values(gen4_space.sample())
            designer.yield_team()


class TestJointMoveLegality:
    """contains() judges each move on its own, so a jointly illegal set can still be a member."""

    def gen6_space(self):
        format_config = FormatConfig.from_showdown("gen6ou")
        search_config = TeamSearchConfig(
            format=format_config, team_size=6, species=SelectionMode.OPTIMIZED, natures=AttributeMode.OPTIMIZED,
            moves=SelectionMode.OPTIMIZED, evs=SelectionMode.OPTIMIZED, gender=SelectionMode.OPTIMIZED,
        )
        return search_config, TeamDesignSpace(search_config, seed=0)

    def find_rejected(self):
        """Return an embodiment contains() accepts but Showdown rejects, if one turns up."""
        search_config, space = self.gen6_space()
        for _ in range(40):
            embodiment = space.sample()
            designer = TeamDesigner(search_config, validate_teams=True, max_attempts=1)
            designer.set_optimizable_parameter_values(embodiment)
            try:
                designer.yield_team()
            except ValueError:
                return search_config, space, embodiment
        return None

    def test_membership_does_not_imply_compilability(self):
        found = self.find_rejected()
        if found is None:
            pytest.skip("no jointly illegal embodiment sampled")
        _, space, embodiment = found
        # Every move is individually legal for its species, which is all contains() can see.
        for pokemon in space.pokemon_keys:
            legal = space.legal_values("moves", embodiment[pokemon]["species"])
            assert all(move in legal for move in embodiment[pokemon]["moves"])
        assert space.contains(embodiment)

    def test_retrying_cannot_rescue_a_designed_embodiment(self):
        """With moves designed the team is deterministic, so every attempt rebuilds it."""
        found = self.find_rejected()
        if found is None:
            pytest.skip("no jointly illegal embodiment sampled")
        search_config, _, embodiment = found
        for attempts in (1, 5):
            designer = TeamDesigner(search_config, validate_teams=True, max_attempts=attempts)
            designer.set_optimizable_parameter_values(embodiment)
            with pytest.raises(ValueError):
                designer.yield_team()

    def test_a_designed_team_is_deterministic(self):
        search_config, space = self.gen6_space()
        designer = TeamDesigner(search_config, validate_teams=False)
        designer.set_optimizable_parameter_values(space.sample())
        assert len({designer.yield_team() for _ in range(3)}) == 1


class TestCoordinateTransform:
    """The union and species-relative coordinate systems describe one design space.

    The guide in docs/codesign_gym_api.md shows this conversion, so it is checked here.
    """

    def space(self):
        format_config = FormatConfig.from_showdown("gen9ou")
        search_config = TeamSearchConfig(
            format=format_config, team_size=2, species=SelectionMode.OPTIMIZED,
            natures=AttributeMode.OPTIMIZED, moves=SelectionMode.OPTIMIZED,
        )
        return TeamDesignSpace(search_config, seed=0)

    @staticmethod
    def union_values(space, param):
        return space.spaces[space.pokemon_keys[0]][param].values

    def to_union(self, space, param, species, relative_index):
        value = space.legal_values(param, species)[relative_index]
        return self.union_values(space, param).index(value)

    def to_species_relative(self, space, param, species, union_index):
        value = self.union_values(space, param)[union_index]
        legal = space.legal_values(param, species)
        return legal.index(value) if value in legal else None

    def test_species_relative_to_union_is_total_and_injective(self):
        space = self.space()
        legal = space.legal_values("moves", "Garchomp")
        indices = [self.to_union(space, "moves", "Garchomp", i) for i in range(len(legal))]
        assert len(set(indices)) == len(legal)

    def test_the_round_trip_is_the_identity(self):
        space = self.space()
        legal = space.legal_values("moves", "Garchomp")
        for relative in range(len(legal)):
            union_index = self.to_union(space, "moves", "Garchomp", relative)
            assert self.to_species_relative(space, "moves", "Garchomp", union_index) == relative

    def test_union_to_species_relative_is_partial(self):
        """Defined exactly on the moves the species can learn."""
        space = self.space()
        union = self.union_values(space, "moves")
        legal = space.legal_values("moves", "Garchomp")
        defined = sum(self.to_species_relative(space, "moves", "Garchomp", j) is not None for j in range(len(union)))
        assert defined == len(legal) < len(union)

    def test_an_index_names_the_same_move_for_every_species(self):
        space = self.space()
        union = self.union_values(space, "moves")
        for _ in range(5):
            embodiment = space.sample()
            row = space.to_index(embodiment)
            decoded = space.from_index(row)
            for pokemon in space.pokemon_keys:
                assert decoded[pokemon]["moves"] == embodiment[pokemon]["moves"]
                for move in embodiment[pokemon]["moves"]:
                    assert union[union.index(move)] == move


@pytest.mark.parametrize("generation, count, has, lacks", [
    (1, 0, (), ("Leftovers",)), (2, 62, ("Leftovers", "Berry"), ("Choice Band",)), (3, 106, ("Choice Band",), ("Life Orb", "Berry")),
    (4, 210, ("Life Orb",), ("Eviolite",)), (5, 239, ("Eviolite", "Fire Gem"), ("Assault Vest",)), (6, 284, ("Charizardite X",), ("Firium Z", "Fire Gem")),
    (7, 339, ("Firium Z",), ("Heavy-Duty Boots",)), (8, 354, ("Heavy-Duty Boots",), ("Booster Energy", "Charizardite X")),
    (9, 249, ("Booster Energy",), ("Firium Z", "Charizardite X")),
])
def test_items_belong_to_the_generation(generation, count, has, lacks):
    format_id = f"gen{generation}customgame"
    items = set(get_parameter_values(format_id, "item", FormatConfig.from_showdown(format_id).showdown_path)) - {None}
    assert len(items) == count and items >= set(has) and not items & set(lacks)


@pytest.mark.parametrize("generation, species, moves", [(1, 151, 164), (2, 251, 250), (3, 389, 353), (4, 525, 466), (5, 689, 558), (6, 794, 617), (7, 926, 673),
                                                        (8, 776, 643), (9, 888, 682)])
def test_species_and_moves_belong_to_the_generation(generation, species, moves):
    format_id = f"gen{generation}customgame"
    path = FormatConfig.from_showdown(format_id).showdown_path
    offered = {kind: set(get_parameter_values(format_id, kind, path)) for kind in ("species", "moves")}
    assert (len(offered["species"]), len(offered["moves"])) == (species, moves)
    assert all(offered[kind] <= set(get_parameter_values(format_id, f"seen_{kind}", path)) for kind in offered)
    assert ("Abra" in offered["species"]) == (generation != 9) and ("Hidden Power" in offered["moves"]) == (generation in range(2, 8))
