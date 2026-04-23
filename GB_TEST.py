from GB_functions import flag_boundary_particles, plot_boundary_heatmap
import pandas as pd
import numpy as np

df = pd.read_hdf("Y:\\Joe_shaker1\\grain_boundarys\\30deg_reg_hex\\82g\\4K_50p\\650\\noGB.hdf5")

df_1 = flag_boundary_particles(df, 2.0)

plot_boundary_heatmap(df_1)

#print(df_1.head())