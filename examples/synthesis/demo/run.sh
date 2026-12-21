#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

DEMOS=(
  "franka_alphabet_soup_basket_demo"
  "franka_black_bowl_bottom_drawer_demo"
  "franka_yellow_white_mug_microwave_demo"
  "franka_libero_object_basket_demo"
  "load_demo_scene_yaml"
  "franka_screw_to_nut_contact_demo"
  "pcb_to_holder_demo"
  "pcb_cylinder_to_random_hole_demo"
)

print_usage() {
  cat <<EOF
Usage: $0 [demo-arguments...]

Interactively select an operation demo and one of its supported scenes. All
arguments are passed to the selected Python script.

Examples:
  $0 --vis
  $0 --port 9000
  $0 --vis --scene-offset 0 0 0
EOF
}

choose_from() {
  local prompt="$1"
  shift
  local choices=("$@")
  local choice

  PS3="${prompt}"
  select choice in "${choices[@]}"; do
    if [[ -n "${choice}" ]]; then
      printf '%s\n' "${choice}"
      return 0
    fi
    echo "Invalid selection: ${REPLY}" >&2
  done
}

if [[ $# -gt 0 ]]; then
  case "$1" in
    -h|--help)
      print_usage
      exit 0
      ;;
  esac
fi

demo_name="$(choose_from "Select a demo: " "${DEMOS[@]}")"

case "${demo_name}" in
  franka_alphabet_soup_basket_demo)
    SCENES=("franka_0_alphabet_soup_basket.yaml")
    ;;
  franka_black_bowl_bottom_drawer_demo)
    SCENES=("franka_black_bowl_bottom_drawer.yaml")
    ;;
  franka_yellow_white_mug_microwave_demo)
    SCENES=("franka_yellow_white_mug_microwave.yaml")
    ;;
  franka_libero_object_basket_demo)
    SCENES=(
      "franka_alphabet_soup_basket.yaml"
      "franka_bbq_sauce_basket.yaml"
      "franka_butter_basket.yaml"
      "franka_chocolate_pudding_basket.yaml"
      "franka_cream_cheese_basket.yaml"
      "franka_ketchup_basket.yaml"
      "franka_milk_basket.yaml"
      "franka_orange_juice_basket.yaml"
      "franka_salad_dressing_basket.yaml"
      "franka_tomato_sauce_basket.yaml"
    )
    ;;
  load_demo_scene_yaml)
    SCENES=(
      "franka_0_cube.yaml"
      "franka_0_cylinder.yaml"
      "rizon4_0_cube.yaml"
      "rizon4_0_cylinder.yaml"
    )
    ;;
  franka_screw_to_nut_contact_demo)
    SCENES=("franka_bolt_nut.yaml")
    ;;
  pcb_to_holder_demo)
    SCENES=("assets/pcb/PCB/scene.yaml")
    ;;
  pcb_cylinder_to_random_hole_demo)
    SCENES=("assets/pcb/Board/scene.yaml")
    ;;
esac

scene_yaml="$(choose_from "Select a scene: " "${SCENES[@]}")"

cd "${REPO_ROOT}"
exec uv run python "examples/synthesis/demo/${demo_name}.py" \
  --scene-yaml "${scene_yaml}" "$@"
