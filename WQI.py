import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
!pip install adjustText
from adjustText import adjust_text


# Load the dataset

file_path = 'RMS - WQI dataset (1).xlsx'

years = [2019, 2020, 2021, 2022, 2023]
all_data = []

sample_columns = {
    'Sampling pt. Inlet- S1': 'Inlet',
    'Sampling pt. Centre- S2': 'Centre',
    'Sampling pt. Outlet S3': 'Outlet'
}

# Load and prepare all five years
for year in years:

    df_year = pd.read_excel(file_path, sheet_name=str(year), header=2)
    df_year = df_year.dropna(subset=['Parameter', 'Seasons'])

    df_long = df_year.melt(
        id_vars=['Parameter', 'Seasons'],
        value_vars=list(sample_columns.keys()),
        var_name='Location',
        value_name='Value'
    )

    df_long['Location'] = df_long['Location'].map(sample_columns)
    df_long['Value'] = pd.to_numeric(df_long['Value'], errors='coerce')

    df_wide = df_long.pivot_table(
        index=['Seasons', 'Location'],
        columns='Parameter',
        values='Value'
    ).reset_index()

    df_wide['Year'] = year
    all_data.append(df_wide)

# Combine all years
df = pd.concat(all_data, ignore_index=True)

# Select common parameters
features = [
    col for col in all_data[0].columns
    if col not in ['Seasons', 'Location', 'Year']
    and all(col in data.columns for data in all_data)
]

df_subset = df[features].dropna()

# Keep matching metadata
df = df.loc[df_subset.index].reset_index(drop=True)
df_subset = df_subset.reset_index(drop=True)

print("Data Loaded. Shape:", df_subset.shape)
print("Parameters:", features)
print("Years:", sorted(df['Year'].unique()))


print(f"Data Loaded. Shape: {df_subset.shape}")

# Bartlett's Test of Sphericity
!pip install factor_analyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity
from factor_analyzer.factor_analyzer import calculate_kmo
from sklearn.preprocessing import StandardScaler

# Checks if the Correlation matrix is an identity matrix (unrelated variables)
chi_square_value, p_value = calculate_bartlett_sphericity(df_subset)

print("\n--- Bartlett's Test of Sphericity ---")
print(f"Chi-Square Value: {chi_square_value:.2f}")
print(f"P-value: {p_value:.4e}")

# Kaiser-Meyer-Olkin (KMO) Test
# Measures sampling adequacy.
kmo_all, kmo_model = calculate_kmo(df_subset)

print("\n--- Kaiser-Meyer-Olkin (KMO) Test ---")
print(f"Overall KMO: {kmo_model:.3f}")


# As per the sources, parameters have different units (e.g., pH vs TDS).
# We must standardize to Mean = 0, Std = 1 to avoid misclassification.
scaler = StandardScaler()
df_std = scaler.fit_transform(df_subset)

# Convert back to DataFrame for readability
df_std = pd.DataFrame(df_std, columns = features)

# Scree Plot
pca_all = PCA()
pca_all.fit(df_std)

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(features) + 1), pca_all.explained_variance_, marker='o')
plt.xlabel("Principal Component Number")
plt.ylabel("Eigenvalues")
plt.title("Scree Plot")
plt.grid()
plt.show()

# Interpretation of Scree Plot:
# A sharp drop indicates important principal components.
# Components with smaller eigenvalues contribute less variance.


# Generate Correlation Heatmap

plt.figure(figsize=(12, 10))

sns.heatmap(
    df_std.corr(),
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    vmin=-1,
    vmax=1,
    center=0
)

plt.title("Correlation Heatmap of Water Quality Parameters")
plt.tight_layout()
plt.show()

# Interpretation of Correlation Heatmap:
# TH shows a strong positive correlation with Ca.
# BOD and COD show a strong positive correlation.
# DO shows a negative correlation with BOD and COD.


n_components = 3
pca = PCA(n_components = n_components)
pca.fit(df_std)

# Get the Unrotated Component Matrix (Loadings)
# Components are rows in sklearn, so we transpose (.T) to match standard table
unrotated_loadings = pd.DataFrame(
    pca.components_.T,
    columns = ['PC1', 'PC2', 'PC3'],
    index = features
)

# Calculate Explained Variance
explained_variance = pca.explained_variance_ratio_ * 100
cumulative_variance = np.cumsum(explained_variance)

print("  Explained Variance by Component ")
print(f"PC1: {explained_variance[0]:.2f}%")
print(f"PC2: {explained_variance[1]:.2f}%")
print(f"PC3: {explained_variance[2]:.2f}%")
print(f"Total Cumulative Variance: {cumulative_variance[-1]:.2f}%")

print("\n--- Table 1: Unrotated Component Matrix ---")
print(unrotated_loadings)
unrotated_loadings.to_csv("Table_1_Unrotated_Loadings.csv")


# biplot visualizes the relationship between sample points and variable vector
def biplot(score, coeff, labels = None):
    xs = score[:, 0]
    ys = score[:, 1]
    n = coeff.shape[0]

    # Scale graph for readability
    scalex = 1.0/(xs.max() - xs.min())
    scaley = 1.0/(ys.max() - ys.min())

    plt.figure(figsize = (12, 9))
    plt.scatter(xs * scalex, ys * scaley, c = 'orange', alpha = 0.5)

    texts = [] # List to store text objects

    # Plot vectors for the 19 parameters
    for i in range(n):
        plt.arrow(0, 0, coeff[i, 0], coeff[i, 1], color = 'r', alpha = 0.8)
        if labels is None:
            txt = plt.text(coeff[i, 0] * 1.15, coeff[i, 1] * 1.15, "Var" + str(i+1))
        else:
            txt = plt.text(coeff[i, 0] * 1.15, coeff[i, 1] * 1.15, labels[i], color = 'b')
        texts.append(txt) # Add text object to list

    # Use adjust_text to prevent overlapping
    adjust_text(texts, arrowprops = dict(arrowstyle = '-', color = 'black', lw = 0.5))
    plt.xlabel(f"PC1 ({explained_variance[0]:.2f}%)")
    plt.ylabel(f"PC2 ({explained_variance[1]:.2f}%)")
    plt.grid()
    plt.title("Biplot (Unrotated PC1 vs PC2)")

# Generate Scores (coordinates of the 45 samples)
scores = pca.transform(df_std)

# Call function
biplot(scores, pca.components_.T, labels = features)
plt.show()

# Biplot: PC1 vs PC3

loadings = pca.components_.T

x = scores[:, 0]
y = scores[:, 2]

scale = 0.7 * max(abs(x).max(), abs(y).max()) / max(abs(loadings[:, [0, 2]]).max(), 0.001)

plt.figure(figsize=(12, 8))

# Plot sample points
plt.scatter(x, y, color='red', s=25)

# Label samples according to station
station = df['Location'].map({'Inlet': '1', 'Centre': '2', 'Outlet': '3'})

for i in range(len(x)):
    plt.text(x[i], y[i], station.iloc[i], color='red', fontsize=9)

# Plot parameter arrows
for i, feature in enumerate(features):
    plt.arrow(0, 0, loadings[i, 0]*scale, loadings[i, 2]*scale,
              color='steelblue', alpha=0.7)

    plt.text(loadings[i, 0]*scale*1.1,
             loadings[i, 2]*scale*1.1,
             feature, color='steelblue', fontsize=10)

plt.xlabel(f"PC1 ({explained_variance[0]:.2f}%)")
plt.ylabel(f"PC3 ({explained_variance[2]:.2f}%)")
plt.title("Biplot (PC1 vs PC3)")
plt.axhline(0, color='black')
plt.axvline(0, color='black')
plt.grid()
plt.show()

# Sklearn PCA does not support Varimax natively. We use a custom function.
# to rotate the Loading Matrix (components) specifically for interpretation.
def varimax(Phi, gamma = 1.0, q = 20, tol = 1e-6):
    p, k = Phi.shape
    R = np.eye(k)
    d = 0
    for i in range(q):
        d_old = d
        Lambda = np.dot(Phi, R)
        u, s, vh = np.linalg.svd(
            np.dot(Phi.T, np.asarray(Lambda)**3 - (gamma/p) * np.dot(Lambda, np.diag(np.diag(np.dot(Lambda.T, Lambda)))))
        )
        R = np.dot(u, vh)
        d = np.sum(s)
        if d_old != 0 and d / d_old < 1 + tol:
            break

    return np.dot(Phi, R)

# Apply rotation to the unrotated loadings extracted in Step 3
rotated_loadings_matrix = varimax(unrotated_loadings.values)

# Create DataFrame for Rotated Loadings
rotated_loadings = pd.DataFrame(
    rotated_loadings_matrix,
    columns = ['PC1 (Urban)', 'PC2 (Sewage/Runoff)', 'PC3 (Response)'],
    index = features
)


# Eigenvalue and Total Variance Table

eigenvalues = pca_all.explained_variance_
variance = pca_all.explained_variance_ratio_ * 100
cumulative = np.cumsum(variance)

variance_table = pd.DataFrame({
    'PCs': range(1, len(features) + 1),
    'Total': eigenvalues,
    '% of Variance': variance,
    'Cum. %': cumulative
})

print("\n--- Eigenvalue and Total Variance Table ---")
print(variance_table.round(3).to_string(index=False))

variance_table.to_csv("Eigenvalue_Variance_Table.csv", index=False)


print("\n--- Table 2: Varimax Rotated Component Matrix ---")
print(rotated_loadings)
rotated_loadings.to_csv("Table_2_Rotated_Loadings.csv")


# CHANGED threshold from 0.5 to 0.3
threshold = 0.31 # Lowering threshold to capture significant associations

print(f"\n--- Significant Parameters per Component (Loading > {threshold}) ---")
for col in rotated_loadings.columns:
    print(f"\n{col} Strong Indicators: ")
    # Sort by absolute value of loading
    sorted_loadings = rotated_loadings[col].abs().sort_values(ascending = False)
    # Print only those > threshold
    print(rotated_loadings.loc[sorted_loadings[sorted_loadings > threshold].index])
    
# We standardize data so parameters with huge units (like TDS) don't
# hide the variation of small parameters (like pH).
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df_subset), columns = features)

plt.figure(figsize = (16, 8))
# Create boxplot
sns.boxplot(data = df_scaled)
plt.xticks(rotation = 90)
plt.title("Relative Variability of Water Quality Parameters (Standardized)")
plt.ylabel("Standardized Deviation (Z-Score)")
plt.axhline(0, color = 'k', linestyle = '--', alpha = 0.5) # Mean line
plt.grid(True, alpha = 0.3)
plt.tight_layout()
plt.show()

# This helps you see outliers in the actual units (e.g., mg/L).
# We will create a grid of small boxplots.

num_cols = 4
num_rows = (len(features) + num_cols - 1) // num_cols # Calc rows needed

plt.figure(figsize = (20, 20))
for i, col in enumerate(features):
    plt.subplot(num_rows, num_cols, i + 1)
    # Using specific colors to match your categories if desired
    sns.boxplot(y = df_subset[col], color = 'skyblue', showmeans = True)
    plt.title(col, fontsize = 10, fontweight = 'bold')
    plt.ylabel(None)
    plt.grid(True, alpha = 0.3)

plt.suptitle("Distribution and Outliers of Original 19 Parameters", fontsize = 16)
plt.tight_layout(rect = [0, 0.03, 1, 0.95])
plt.show()


# PC1 vs PC2 and PC1 vs PC3 Graphs

pca_df = pd.DataFrame(scores, columns=['PC1', 'PC2', 'PC3'])
pca_df['Seasons'] = df['Seasons'].values

loadings = pca.components_.T

fig, axes = plt.subplots(2, 2, figsize=(18, 14))

def plot_biplot(ax, pc_x, pc_y, title, show_seasons=False):

    x = scores[:, pc_x]
    y = scores[:, pc_y]

    scale = 0.75 * max(abs(x).max(), abs(y).max()) / max(abs(loadings[:, [pc_x, pc_y]]).max(), 0.001)

    # Display different colours for each season
    if show_seasons:
    
        colors = {'Summer': 'orange', 'Monsoon': 'blue', 'Winter': 'green'}
    
        for season, color in colors.items():
            indices = df['Seasons'].str.strip() == season
    
            ax.scatter(x[indices], y[indices],
                       color=color, label=season, s=30, alpha=0.8)
    
        ax.legend(title='Seasons', fontsize=9)
    
    else:
        ax.scatter(x, y, color='red', s=25, alpha=0.8)

    # Plot parameter arrows
    for i, feature in enumerate(features):
        ax.arrow(0, 0,
                 loadings[i, pc_x] * scale,
                 loadings[i, pc_y] * scale,
                 color='steelblue', alpha=0.7)

        ax.text(loadings[i, pc_x] * scale * 1.1,
                loadings[i, pc_y] * scale * 1.1,
                feature, color='steelblue', fontsize=9)

    ax.set_xlabel(f"PC{pc_x+1} ({explained_variance[pc_x]:.2f}%)")
    ax.set_ylabel(f"PC{pc_y+1} ({explained_variance[pc_y]:.2f}%)")
    ax.set_title(title, fontsize=13)
    ax.axhline(0, color='black')
    ax.axvline(0, color='black')
    ax.grid()

# Top left
plot_biplot(axes[0, 0], 0, 1, "PC1 vs PC2")

# Top right
plot_biplot(axes[0, 1], 0, 1, "PC1 vs PC2 (Seasons)", True)

# Bottom left
plot_biplot(axes[1, 0], 0, 2, "PC1 vs PC3")

# Bottom right
plot_biplot(axes[1, 1], 0, 2, "PC1 vs PC3 (Seasons)", True)

plt.tight_layout()
plt.show()


from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize = (10, 8))
ax = fig.add_subplot(111, projection = '3d')

x = pca_df['PC1']
y = pca_df['PC2']
z = pca_df['PC3']

if 'Seasons' in pca_df.columns:
    # Map seasons to colors
    seasons = pca_df['Seasons'].unique()
    colors = ['r', 'b', 'g', 'y'] # Add more if needed
    for season, color in zip(seasons, colors):
        indices = pca_df['Seasons'] == season
        ax.scatter(x[indices], y[indices], z[indices], c = color, label = season, s = 50)
    ax.legend()
else:
    ax.scatter(x, y, z, c = 'purple', s = 50)

ax.set_xlabel('PC1 (Urban)')
ax.set_ylabel('PC2 (Sewage)')
ax.set_zlabel('PC3 (Response)')
ax.set_title('3D Ordination of Water Quality Samples')
plt.show()

