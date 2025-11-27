import json
import re
import html
from pathlib import Path
from collections import defaultdict
import graphviz

# --- CONFIGURATION ---
INPUT_FILE = Path("family_tree_v3_openai.json")
OUTPUT_FILENAME = "family_tree"  # graphviz adds extension automatically


def get_generation(pid):
    """
    Extracts generation number from ID for alignment ranking.
    Assumes format 'Gen-Index' (e.g., '1-1', '5-10').
    Returns 999 if format doesn't match (puts them at the bottom).
    """
    match = re.match(r"^(\d+)-", pid)
    if match:
        return int(match.group(1))
    # Handle special prefixes if they exist in your specific book
    if pid.startswith("A-"):
        return 100
    if pid.startswith("B-"):
        return 101
    return 999


def main():
    if not INPUT_FILE.exists():
        print(f"Error: {INPUT_FILE} not found.")
        return

    print(f"Reading {INPUT_FILE}...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Create Digraph object
    # Engine: sfdp (Scalable Force-Directed Placement) is essential for 1000+ nodes
    dot = graphviz.Digraph("FamilyTree", comment="Genealogy Tree", engine="sfdp")

    # --- LARGE GRAPH AESTHETICS & PHYSICS ---
    dot.attr(layout="sfdp")
    dot.attr(smoothing="triangle")  # Smooths the layout
    dot.attr(overlap="prism")  # Handles node overlap efficiently
    dot.attr(overlap_scaling="2.0")  # Pushes overlapping nodes further apart
    dot.attr(splines="false")  # Straight edges (Curved is too expensive for 5k nodes)

    # Tuning forces to spread out the "hairball"
    dot.attr(K="0.6")  # Spring constant (higher = more spread)
    dot.attr(repulsiveforce="1.5")  # Pushes nodes away from each other

    dot.attr(outputorder="edgesfirst")  # Draw nodes ON TOP of edges
    dot.attr(bgcolor="#FFFFFF")  # White background

    # Default styles
    # Use tiny points for the mass of nodes to keep file size down
    dot.attr(
        "node",
        shape="point",
        width="0.05",
        height="0.05",
        style="filled",
        color="#555555",
    )
    # Semi-transparent edges allow seeing structure in dense areas
    dot.attr("edge", color="#44444440", arrowsize="0.3", penwidth="0.3")

    # 1. Collect Nodes and Group by Generation
    generations = defaultdict(list)
    valid_ids = set()

    for person in data:
        pid = person.get("id")
        if not pid:
            continue

        valid_ids.add(pid)
        gen = get_generation(pid)
        generations[gen].append(person)

    # 2. Add Nodes with Visual Encoding
    # We color-code generations to make the tree structure visible in the cloud

    for gen, people in generations.items():
        for p in people:
            pid = p.get("id")
            name = p.get("name", "Unknown")

            # Base Attributes
            # We add labels back but keep them simple to avoid rendering issues
            # Using a tiny font size for mass nodes so they don't clutter
            label = f"{pid}\n{name}"

            attrs = {
                "label": label,
                "fontsize": "8",
                "fontname": "Arial",
                "color": "#555555",
                "fillcolor": "#E8F0FE",  # Light blue fill for readability
                "style": "filled",
                "shape": "box",  # Box shape to contain text
                "width": "0.1",
                "height": "0.1",
                "margin": "0.05",
            }

            # Apply Styles based on Generation
            if gen == 1:
                # Root Ancestors: Big, Red, Prominent
                attrs.update(
                    {
                        "shape": "ellipse",
                        "width": "0.5",
                        "color": "#FF0000",
                        "fillcolor": "#FFCCCC",
                        "fontsize": "24",
                        "fontcolor": "black",
                        "penwidth": "2.0",
                        "root": "true",  # Hint to sfdp to center this
                    }
                )
            elif gen == 2:
                # Gen 2: Orange
                attrs.update(
                    {
                        "shape": "ellipse",
                        "fontsize": "16",
                        "color": "#FF7F00",
                        "fillcolor": "#FFE0B2",
                        "width": "0.3",
                    }
                )
            elif gen == 3:
                # Gen 3: Gold
                attrs.update(
                    {
                        "shape": "ellipse",
                        "fontsize": "14",
                        "color": "#DAA520",
                        "fillcolor": "#FFF8DC",
                    }
                )
            elif gen == 4:
                # Gen 4: Green
                attrs.update(
                    {"fontsize": "10", "color": "#228B22", "fillcolor": "#E0F2F1"}
                )
            elif gen == 5:
                # Gen 5: Blue
                attrs.update(
                    {"fontsize": "10", "color": "#0000FF", "fillcolor": "#CCCCFF"}
                )
            elif gen == 6:
                # Gen 6: Purple
                attrs.update(
                    {"fontsize": "10", "color": "#800080", "fillcolor": "#80FFFF"}
                )
            elif gen == 7:
                # Gen 7: Brown
                attrs.update(
                    {"fontsize": "10", "color": "#A52A2A", "fillcolor": "#FF8080"}
                )
            elif gen >= 8:
                # Gen 8: Gray
                attrs.update(
                    {"fontsize": "10", "color": "#808080", "fillcolor": "#808080"}
                )
            dot.node(pid, **attrs)

    # 3. Add Edges
    edge_count = 0

    for person in data:
        parent_id = person.get("id")
        children = person.get("children", [])

        if not parent_id:
            continue

        for child in children:
            child_id = child.get("id")

            if child_id:
                if child_id not in valid_ids:
                    # Ghost nodes (children not listed as main entries)
                    dot.node(
                        child_id,
                        label=f"{child_id}",
                        shape="point",
                        width="0.02",
                        color="#aaaaaa",
                    )
                    valid_ids.add(child_id)

                dot.edge(parent_id, child_id)
                edge_count += 1

    print(
        f"Generated graph structure with {len(valid_ids)} nodes and {edge_count} relationships."
    )

    # Render to PDF
    print(f"Rendering to {OUTPUT_FILENAME}.pdf using 'sfdp' engine...")
    try:
        # Force sfdp engine
        dot.render(OUTPUT_FILENAME, view=False, format="pdf", engine="sfdp")
        print(f"Success! Saved to {OUTPUT_FILENAME}.pdf")
    except Exception as e:
        print(f"Error rendering PDF: {e}")
        print("Ensure Graphviz is installed and in your PATH.")


if __name__ == "__main__":
    main()
