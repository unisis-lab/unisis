#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

TASK_SCRIPTS=(
  "examples/synthesis/libero/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml.py"
  "examples/synthesis/libero/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.yaml.py"
  "examples/synthesis/libero/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.yaml.py"
  "examples/synthesis/libero/libero_10/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove.yaml.py"
  "examples/synthesis/libero/libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_10/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_10/LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate.yaml.py"
  "examples/synthesis/libero/libero_10/LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate.yaml.py"
  "examples/synthesis/libero/libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_bbq_sauce_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_butter_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_chocolate_pudding_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_cream_cheese_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_milk_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_orange_juice_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_salad_dressing_and_place_it_in_the_basket.yaml.py"
  "examples/synthesis/libero/libero_object/pick_up_the_tomato_sauce_and_place_it_in_the_basket.yaml.py"
)

print_usage() {
  cat <<EOF
Usage: $0 [trial-arguments...]

Start the LIBERO task trial runner with TASK_SCRIPTS defined in this file.
All arguments are passed as trial arguments, for example -n or --record-samples.

Examples:
  $0 -n 10
  $0 -n 10 --record-samples
  $0 -n 10 --workers 4 --record-samples
EOF
}

if [[ $# -gt 0 ]]; then
  case "$1" in
    -h|--help)
      print_usage
      echo
      cd "${REPO_ROOT}"
      exec uv run python "examples/synthesis/libero/run_task_trials.py" --help
      ;;
  esac
fi

cd "${REPO_ROOT}"
exec uv run python "examples/synthesis/libero/run_task_trials.py" \
  "${TASK_SCRIPTS[@]}" "$@"
