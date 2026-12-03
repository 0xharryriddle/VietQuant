"""Run a third of the recipes end to end (split over files to keep each one fast)."""

from __future__ import annotations

import pytest
from recipes_support import check_recipe, slice_of


@pytest.mark.parametrize("recipe_id", slice_of(1))
def test_recipes_run(recipe_id: str):
    check_recipe(recipe_id)
