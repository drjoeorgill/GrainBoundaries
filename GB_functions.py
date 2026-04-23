from itertools import count

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def flag_boundary_particles(df, min_mismatches=2):
    """
    Identifies particles on a phase boundary.
    """
    # 1. Create the lookup dictionary {frame: {particle: c1}}
    lookup = (
        df.groupby(level=0)
        .apply(lambda x: x.set_index('particle')['c1'].to_dict())
        .to_dict()
    )

    def check_neighbors(row):
        frame_idx = row.name
        current_c1 = row['c1']
        neighbors = row['neighbours']
        frame_map = lookup.get(frame_idx, {})
        
        mismatches = sum(
            1 for n_id in neighbors 
            if n_id in frame_map and frame_map[n_id] != current_c1
        )
        return mismatches >= min_mismatches

    # Apply and return the new DataFrame
    df_out = df.copy()
    df_out['is_boundary'] = df_out.apply(check_neighbors, axis=1)
    count = df_out['is_boundary'].sum()
    total = len(df_out)
    print(f"Detected {count} boundary particles out of {total} total ({100*count/total:.2f}%)")
    return df_out




def plot_boundary_heatmap(df, bins=100, cmap='plasma', save_path=None):
    """
    Creates a 2D density map of boundary particle positions across all frames.
    
    Parameters:
    df (DataFrame): The DataFrame containing 'x', 'y', and 'is_boundary'.
    bins (int): Resolution of the heatmap (higher = more detail).
    cmap (str): Colormap (e.g., 'hot', 'inferno', 'magma', 'viridis').
    save_path (str): Path to save the image file (optional).
    """
    # 1. Filter for only the boundary particles
    boundary_data = df[df['is_boundary'] == True]
    
    if boundary_data.empty:
        print("No boundary particles found to plot.")
        return

    # 2. Setup the plot
    plt.figure(figsize=(10, 8))
    
    # 3. Create the 2D Histogram
    # cmin=1 hides the 'zero' bins so the background stays clean
    counts, xedges, yedges, im = plt.hist2d(
        boundary_data['x'], 
        boundary_data['y'], 
        bins=bins, 
        cmap=cmap,
        cmin=1
    )
    
    # 4. Formatting
    plt.colorbar(im, label='Boundary Persistence (Counts)')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Time-Averaged Boundary Heatmap')
    plt.gca().set_aspect('equal', adjustable='box')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to {save_path}")
        
    plt.show()