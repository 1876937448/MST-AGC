import os
import pandas as pd
import numpy as np
import torch
import ast  # For safely parsing string representations of lists
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pickle

# Feature category definitions
FEATURE_CATEGORIES = {
    "annual_climate": ['Tem_Avg', 'Tem_Std', 'Tem_Max', 'Tem_Min', 'Rain_Total', 'Rain_Std', 'Sun_Total',
                       'Sun_Total_4_9', 'Sun_Std',
                       'GDD_4_5', 'GDD_6_7', 'GDD_8_9', 'EffectiveRain_4_5',
                       'NoRain_Days_6_7', 'Sun_4_5', 'Sun_6_7', 'Sun_8_9',
                       'Dry_Days_4_9', 'Max_Tem_4_9', 'Hot_Days_30C_4_9', 'Rain_Median_4_9',
                       'Max_Con_Dry_4_9', 'Rainy_Days_4_9', 'Heavy_Rain_4_9',
                       'Avg_Tem_4_9', 'Total_Rain_4_9'],
    "annual_agri_inputs": ['Agr_fer_per', 'Nit_fer_per', 'Pho_fer_per',
                           'Por_fer_per', 'Com_fer_per', 'Pesticde_per'],
    "annual_ndvi": ['NDVI_Total', 'NDVI_Mean', 'NDVI_Max', 'NDVI_Min', 'NDVI_Var',
                    'Peak_NDVI_7_8', 'NDVI_Integral_4_9', 'Slope_5_6', 'Slope_8_9'],

    "monthly_climate": ['Tem_Avg', 'Tem_Max', 'Tem_Min', 'Rain_Total', 'Sun_Total'],
    "monthly_ndvi": ['NDVI'],

    "daily_climate": ['Avg_Tem', 'Max_Tem', 'Min_Tem', 'Rain', 'Sun'],

    # 23 annual features with absolute correlation > 0.2
    "annual_abs_02": ['NDVI_Max', 'Rainy_Days_4_9', 'Dry_Days_4_9', 'Rain_Median_4_9', 'Sun_Std', 'NDVI_Total',
                      'NDVI_Mean', 'Hot_Days_30C_4_9', 'GDD_8_9', 'Sun_4_5', 'Max_Tem_4_9',
                      'NDVI_Var', 'NDVI_Integral_4_9', 'Pho_fer_per',
                      'Total_Rain_4_9', 'Rain_Total', 'Avg_Tem_4_9',
                      'EffectiveRain_4_5', 'Tem_Std', 'Slope_5_6',
                      'Sun_Total_4_9', 'Tem_Min', 'NoRain_Days_6_7'],

    # 23 annual features with absolute correlation > 0.1
    "annual_abs_01": ['Dry_Days_4_9', 'Sun_Std', 'Sun_4_5', 'Pho_fer_per', 'Tem_Std',
                      'Slope_5_6', 'Sun_Total_4_9', 'NoRain_Days_6_7', 'Sun_Total', 'Sun_6_7',
                      'Por_fer_per', 'Max_Con_Dry_4_9', 'Nit_fer_per',
                      'Agr_fer_per', 'Heavy_Rain_4_9', 'Peak_NDVI_7_8', 'Tem_Avg', 'Tem_Min',
                      'EffectiveRain_4_5', 'Avg_Tem_4_9',
                      'Rain_Total', 'Total_Rain_4_9', 'NDVI_Integral_4_9',
                      'NDVI_Var', 'Max_Tem_4_9', 'GDD_8_9', 'Hot_Days_30C_4_9',
                      'NDVI_Mean', 'NDVI_Total', 'Rain_Median_4_9', 'Rainy_Days_4_9', 'NDVI_Max'],

    # 11 annual features with absolute correlation > 0.3
    "annual_abs_03": ['Dry_Days_4_9', 'Sun_Std', 'Sun_4_5', 'Max_Tem_4_9', 'GDD_8_9',
                      'Hot_Days_30C_4_9', 'NDVI_Mean', 'NDVI_Total', 'Rain_Median_4_9', 'Rainy_Days_4_9', 'NDVI_Max']
}

STATIC_FEATURES = ['Rdls']
TARGET = 'Maize_yield'


class TemporalDataProcessor:
    def __init__(self, annual_path, monthly_path, daily_path,
                 adj_list_path, rdls_path, yield_path,
                 feature_combinations=None, hist_len=3):
        """
        :param hist_len: Length of historical data (in years)
        :param adj_list_path: Adjacency list file path
        """
        # Load all data
        self.annual_df = pd.read_csv(annual_path)
        self.monthly_df = pd.read_csv(monthly_path)
        self.daily_df = pd.read_csv(daily_path)
        self.adj_list_df = pd.read_csv(adj_list_path)
        self.rdls_df = pd.read_csv(rdls_path)
        self.yield_df = pd.read_csv(yield_path)

        # Print data types and first few rows after loading
        print(f"annual_df type: {type(self.annual_df)}")
        print(f"annual_df first few rows:\n{self.annual_df.head()}")

        print(f"monthly_df type: {type(self.monthly_df)}")
        print(f"monthly_df first few rows:\n{self.monthly_df.head()}")

        print(f"daily_df type: {type(self.daily_df)}")
        print(f"daily_df first few rows:\n{self.daily_df.head()}")

        print(f"adj_list_df type: {type(self.adj_list_df)}")
        print(f"adj_list_df first few rows:\n{self.adj_list_df.head()}")

        print(f"rdls_df type: {type(self.rdls_df)}")
        print(f"rdls_df first few rows:\n{self.rdls_df.head()}")

        print(f"yield_df type: {type(self.yield_df)}")
        print(f"yield_df first few rows:\n{self.yield_df.head()}")

        # Feature combination configuration
        self.feature_combinations = feature_combinations or [
            # 1. Original dataset: using all original annual features
            ['annual_climate', 'annual_agri_inputs', 'annual_ndvi',
             'monthly_climate', 'monthly_ndvi', 'daily_climate'],
            # 2. Dataset with absolute correlation > 0.2: using 24 filtered annual features
            ['annual_abs_02', 'monthly_climate', 'monthly_ndvi', 'daily_climate'],

            ['annual_abs_01', 'monthly_climate', 'monthly_ndvi', 'daily_climate'],
            # 6. Dataset with absolute correlation > 0.3: using 11 filtered annual features
            ['annual_abs_03', 'monthly_climate', 'monthly_ndvi', 'daily_climate']
        ]
        self.hist_len = hist_len

        # Step 1: Create ID mappings
        self._create_id_mappings()

        # Step 2: Apply ID mappings to all data
        self._apply_id_mappings()

        # Step 3: Add county ID consistency check
        self._check_county_consistency()

        # Get the range of years
        self.min_year = self.annual_df['Year'].min()
        self.max_year = self.annual_df['Year'].max()

        # Process adjacency list
        self.process_adjacency_list()

        # Initialize standardizers
        self.scalers = {
            'annual': StandardScaler(),
            'monthly': StandardScaler(),
            'daily': StandardScaler(),
            'static': StandardScaler(),
        }
        self.target_scaler = StandardScaler()

    def _create_id_mappings(self):
        """Create mappings from original ID to continuous index (0-81)"""
        # Collect all county IDs
        all_ids = set()

        # Collect IDs from all data sources
        for df in [self.annual_df, self.monthly_df, self.daily_df, self.yield_df, self.rdls_df, self.adj_list_df]:
            if 'CO_ID' in df.columns:
                all_ids.update(df['CO_ID'].unique())
            elif 'County_ID' in df.columns:
                all_ids.update(df['County_ID'].unique())

        # Convert to integers and sort
        sorted_ids = sorted([int(id) for id in all_ids if str(id).isdigit()])

        # Ensure there are 82 counties
        if len(sorted_ids) != 82:
            print(f"Warning: Found {len(sorted_ids)} counties, but there should be 82")
            # Fill missing IDs
            for id in range(min(sorted_ids), max(sorted_ids) + 1):
                if id not in sorted_ids and len(sorted_ids) < 82:
                    sorted_ids.append(id)
            sorted_ids = sorted(sorted_ids[:82])  # Ensure only 82 counties

        self.id_to_idx = {id: idx for idx, id in enumerate(sorted_ids)}
        self.idx_to_id = {idx: id for id, idx in self.id_to_idx.items()}
        self.county_ids = sorted_ids  # Store original ID list

        print(f"Created ID mapping: {len(self.id_to_idx)} counties")
        print(f"Example mapping: {list(self.id_to_idx.items())[:5]}")

    def _apply_id_mappings(self):
        """Apply ID mappings to all dataframes"""
        # Apply mapping to all dataframes
        for df in [self.annual_df, self.monthly_df, self.daily_df, self.yield_df, self.rdls_df]:
            if 'CO_ID' in df.columns:
                # Add new column county_idx
                df['county_idx'] = df['CO_ID'].map(self.id_to_idx)

        # Process adjacency list dataframe
        if 'County_ID' in self.adj_list_df.columns:
            self.adj_list_df['county_idx'] = self.adj_list_df['County_ID'].map(self.id_to_idx)

        # Verify mapping results
        for df in [self.annual_df, self.monthly_df, self.daily_df, self.yield_df, self.rdls_df, self.adj_list_df]:
            if 'county_idx' in df.columns:
                min_idx = df['county_idx'].min()
                max_idx = df['county_idx'].max()
                print(f"Dataframe index range: {min_idx}-{max_idx}")
                assert min_idx >= 0 and max_idx < len(self.id_to_idx), "Index out of range!"

    def _check_county_consistency(self):
        """Verify that all data sources contain the same set of county IDs"""
        sources = {
            "annual": set(self.annual_df['county_idx'].dropna().unique()),
            "monthly": set(self.monthly_df['county_idx'].dropna().unique()),
            "daily": set(self.daily_df['county_idx'].dropna().unique()),
            "yield": set(self.yield_df['county_idx'].dropna().unique()),
            "rdls": set(self.rdls_df['county_idx'].dropna().unique()),
            "adj_list": set(self.adj_list_df['county_idx'].dropna().unique())
        }

        # Get the base ID set (based on the annual data)
        base_ids = sources["annual"]
        expected_count = len(base_ids)

        # Verify ID consistency across data sources
        for name, ids in sources.items():
            missing = base_ids - ids
            extra = ids - base_ids

            if missing:
                print(f"⚠️ Warning: {name} data is missing {len(missing)} counties: {sorted(missing)}")
            if extra:
                print(f"⚠️ Warning: {name} data contains {len(extra)} extra counties: {sorted(extra)}")

        # Verify total count
        if len(base_ids) != 82:
            print(f"⚠️ Critical error: County count mismatch! Should be 82, but found {len(base_ids)}")
        else:
            print(f"✅ Verification passed: All data sources contain the consistent set of 82 county indices")

    def build_static_feat_matrix(self):
        """Build static feature matrix - using continuous indices"""
        # Create a feature matrix with 82 rows
        static_feat_matrix = np.zeros((82, 1))  # Assume only Rdls feature

        # Fill in feature values
        for _, row in self.rdls_df.iterrows():
            if 'county_idx' in row and not pd.isna(row['county_idx']):
                idx = int(row['county_idx'])
                static_feat_matrix[idx] = row['Rdls']

        print(f"Static feature matrix shape: {static_feat_matrix.shape}")

        # Standardize the static feature matrix
        static_feat_matrix_std = self.scalers['static'].fit_transform(static_feat_matrix)
        return torch.tensor(static_feat_matrix_std, dtype=torch.float32)

    def process_adjacency_list(self):
        """Create adjacency dictionary from adjacency list file - using continuous indices"""
        # Initialize adjacency dictionary
        self.adj_list = {}

        # Iterate through adjacency list dataframe
        for _, row in self.adj_list_df.iterrows():
            county_id = row['County_ID']
            neighbors_str = row['Neighbors']

            # Safely convert the string to a list
            try:
                neighbors_list = ast.literal_eval(neighbors_str)
            except:
                print(f"Warning: Unable to parse neighbors list: {neighbors_str}")
                neighbors_list = []

            # Convert to integers
            neighbors_list = [int(n) for n in neighbors_list if str(n).isdigit()]

            # Get the index for the current county
            if county_id in self.id_to_idx:
                idx_i = self.id_to_idx[county_id]
                neighbors_idx = []

                # Get the indices of neighbors
                for neighbor_id in neighbors_list:
                    if neighbor_id in self.id_to_idx:
                        idx_j = self.id_to_idx[neighbor_id]
                        neighbors_idx.append(idx_j)
                    else:
                        print(f"Warning: Neighbor ID {neighbor_id} not in mapping")

                # Save the adjacency relationships
                self.adj_list[idx_i] = neighbors_idx
                print(f"County {county_id} (index {idx_i}) has {len(neighbors_idx)} neighbors: {neighbors_idx}")
            else:
                print(f"Warning: Skipping invalid county ID {county_id} (not in mapping)")

        # Ensure all 82 counties have adjacency information
        missing_counties = []
        for idx in range(82):
            if idx not in self.adj_list:
                missing_counties.append(idx)
                self.adj_list[idx] = [idx]  # Add self-loop

        if missing_counties:
            print(f"Warning: Missing adjacency information for {len(missing_counties)} counties, self-loops added")

        # Check for isolated nodes (nodes with no neighbors)
        isolated_nodes = []
        for idx, neighbors in self.adj_list.items():
            if len(neighbors) == 0:
                isolated_nodes.append(idx)
                self.adj_list[idx] = [idx]  # Add self-loop

        if isolated_nodes:
            print(f"Warning: Found isolated nodes: {isolated_nodes}, self-loops added")

        print(f"Adjacency list created, contains adjacency relationships for {len(self.adj_list)} nodes")

        # Create geo_adj matrix and print
        geo_adj = np.zeros((82, 82))  # Assuming 82 counties
        for county_idx, neighbors in self.adj_list.items():
            for neighbor_idx in neighbors:
                geo_adj[county_idx, neighbor_idx] = 1  # Mark adjacency as 1

        print("Adjacency matrix (geo_adj):")
        print(geo_adj)  # Print geo_adj result

        # Verify adjacency relationships
        total_edges = np.sum(geo_adj)  # Calculate the total number of non-zero entries, i.e., adjacency relationships
        print(f"Total adjacency relationships (geo_adj): {total_edges}")

        # Calculate real connections (excluding self-loops)
        real_connections = np.sum(geo_adj) - np.trace(geo_adj)  # Excluding self-loops
        print(f"Real adjacency relationships: {real_connections} (excluding self-loops)")

        return geo_adj  # Return the generated adjacency matrix geo_adj

    def get_selected_features(self, combination_name, feature_type):
        """
        Get features for a specified combination and type

        :param feature_type: 'annual', 'monthly', or 'daily'
        :param combination_name: Feature combination name
        """
        features = []
        for category in combination_name:
            if feature_type in category:
                features.extend(FEATURE_CATEGORIES[category])
        return features

    def prepare_samples(self, combination_name):
        """Prepare samples for a specified feature combination - using continuous indices"""
        samples = []

        # Get the feature list
        annual_features = self.get_selected_features(combination_name, 'annual')
        monthly_features = self.get_selected_features(combination_name, 'monthly')
        daily_features = self.get_selected_features(combination_name, 'daily')

        print(f"Preparing samples - Annual features: {len(annual_features)}, "
              f"Monthly features: {len(monthly_features)}, "
              f"Daily features: {len(daily_features)}")

        # Use county_idx column instead of CO_ID
        for county_idx in tqdm(range(82), desc="Processing county data"):
            # Get all available years for this county
            county_years = sorted(self.annual_df[self.annual_df['county_idx'] == county_idx]['Year'].unique())

            for idx, target_year in enumerate(county_years):
                if idx < self.hist_len:  # Skip years with insufficient historical data
                    continue

                # Get historical annual data
                hist_years = county_years[idx - self.hist_len:idx]
                hist_annual_data = []
                for year in hist_years:
                    year_data = self.annual_df[
                        (self.annual_df['county_idx'] == county_idx) &
                        (self.annual_df['Year'] == year)
                        ][annual_features]
                    if not year_data.empty:
                        hist_annual_data.append(year_data.values[0])

                # Get historical monthly data
                hist_monthly_data = []
                for year in hist_years:
                    monthly_data = self.monthly_df[
                        (self.monthly_df['county_idx'] == county_idx) &
                        (self.monthly_df['Year'] == year) &
                        (self.monthly_df['Month'].between(4, 9))
                        ][monthly_features]
                    if len(monthly_data) == 6:
                        hist_monthly_data.append(monthly_data.values)

                # Get current year's daily data
                daily_data = self.daily_df[
                    (self.daily_df['county_idx'] == county_idx) &
                    (self.daily_df['Year'] == target_year) &
                    (self.daily_df['Month'].between(4, 9))
                    ][daily_features]

                # Get target yield
                target = self.yield_df[
                    (self.yield_df['county_idx'] == county_idx) &
                    (self.yield_df['Year'] == target_year)
                    ]['Maize_yield'].values

                # Check data integrity
                if len(hist_annual_data) == self.hist_len and len(hist_monthly_data) == self.hist_len and len(
                        daily_data) >= 150 and len(target) > 0:
                    sample = {
                        'county_id': county_idx,  # Store index from 0 to 81
                        'year': target_year,
                        'hist_annual': np.array(hist_annual_data, dtype=np.float32),
                        'hist_monthly': np.array(hist_monthly_data, dtype=np.float32),
                        'current_daily': daily_data.values.astype(np.float32),
                        'static': self.rdls_df[self.rdls_df['county_idx'] == county_idx]['Rdls'].values[0],
                        'target': target[0]
                    }
                    samples.append(sample)
        return samples

    def split_dataset(self, samples):
        """Split dataset by year"""
        years = np.array([s['year'] for s in samples])

        # Split masks: Select different year ranges
        train_mask = years <= 2018
        val_mask = (years > 2018) & (years <= 2019)
        test_mask = years > 2019

        # Output key checks
        print(f"train_mask: {train_mask.sum()}, val_mask: {val_mask.sum()}, test_mask: {test_mask.sum()}")

        return {
            'train': [s for s, m in zip(samples, train_mask) if m],
            'val': [s for s, m in zip(samples, val_mask) if m],
            'test': [s for s, m in zip(samples, test_mask) if m]
        }

    def standardize_dataset(self, dataset):
        """Standardize dataset"""
        print("Starting standardization of dataset...")

        train_data = dataset['train']

        # Standardize annual data
        all_annual = np.vstack([s['hist_annual'] for s in train_data])
        print(f"Shape of annual data before standardization: {all_annual.shape}")
        self.scalers['annual'].fit(all_annual.reshape(-1, all_annual.shape[-1]))

        # Standardize monthly data
        all_monthly = np.vstack([s['hist_monthly'] for s in train_data])
        print(f"Shape of monthly data before standardization: {all_monthly.shape}")
        self.scalers['monthly'].fit(all_monthly.reshape(-1, all_monthly.shape[-1]))

        # Standardize daily data
        all_daily = np.vstack([s['current_daily'] for s in train_data])
        print(f"Shape of daily data before standardization: {all_daily.shape}")
        self.scalers['daily'].fit(all_daily)

        # Standardize static data
        all_static = np.array([s['static'] for s in train_data]).reshape(-1, 1)
        print(f"Shape of static data before standardization: {all_static.shape}")
        self.scalers['static'].fit(all_static)

        # Standardize target data
        all_targets = np.array([s['target'] for s in train_data]).reshape(-1, 1)
        print(f"Shape of target data before standardization: {all_targets.shape}")
        self.target_scaler.fit(all_targets)

        # Standardize samples using standardize_samples function
        def standardize_samples(samples):
            """Standardize samples"""
            standardized = []
            for s in samples:
                # Standardize annual data
                hist_annual = s['hist_annual']
                hist_annual_std = self.scalers['annual'].transform(
                    hist_annual.reshape(-1, hist_annual.shape[-1])).reshape(hist_annual.shape)

                # Standardize monthly data
                hist_monthly = s['hist_monthly']
                hist_monthly_std = self.scalers['monthly'].transform(
                    hist_monthly.reshape(-1, hist_monthly.shape[-1])).reshape(hist_monthly.shape)

                # Standardize daily data
                current_daily_std = self.scalers['daily'].transform(s['current_daily'])

                # Standardize static data
                static_std = self.scalers['static'].transform([[s['static']]])[0, 0]

                # Standardize target data
                target_std = self.target_scaler.transform([[s['target']]])[0, 0]

                standardized.append({
                    'county_id': s['county_id'],  # Already in 0-81 index
                    'year': s['year'],
                    'hist_annual': hist_annual_std,
                    'hist_monthly': hist_monthly_std,
                    'current_daily': current_daily_std,
                    'static': static_std,
                    'target': target_std
                })
            return standardized

        # Return standardized dataset
        return {
            'train': standardize_samples(dataset['train']),
            'val': standardize_samples(dataset['val']),
            'test': standardize_samples(dataset['test'])
        }

    def create_datasets(self):
        """Create datasets for each feature combination"""
        datasets = {}

        for combo in self.feature_combinations:
            print(f"\nProcessing feature combination: {combo}")
            combo_name = "_".join(combo)

            samples = self.prepare_samples(combo)
            print(f"Number of samples: {len(samples)}")

            # Split dataset
            dataset = self.split_dataset(samples)
            print(
                f"Split dataset: {len(dataset['train'])} train, {len(dataset['val'])} val, {len(dataset['test'])} test")

            # Standardize dataset
            std_dataset = self.standardize_dataset(dataset)
            static_feat_matrix = self.build_static_feat_matrix()

            # Get sample dimensions
            sample = std_dataset['train'][0]
            annual_dim = sample['hist_annual'].shape[-1]
            monthly_dim = sample['hist_monthly'].shape[-1]
            daily_dim = sample['current_daily'].shape[-1]

            datasets[combo_name] = {
                'train': std_dataset['train'],
                'val': std_dataset['val'],
                'test': std_dataset['test'],
                'adj_list': self.adj_list,  # Save adjacency list
                'county_ids': self.county_ids,  # Keep original ID list
                'id_to_idx': self.id_to_idx,  # Keep mapping
                'idx_to_id': self.idx_to_id,  # Keep reverse mapping
                'target_scaler': self.target_scaler,
                'static_feat_matrix': static_feat_matrix,
                'geo_adj': self.process_adjacency_list(),  # Add geo_adj
                'feature_dims': {
                    'annual': annual_dim,
                    'monthly': monthly_dim,
                    'daily': daily_dim,
                    'static': 1
                }
            }

            print(f"Combination '{combo_name}' created: "
                  f"{len(std_dataset['train'])} train samples, "
                  f"{len(std_dataset['val'])} val samples, "
                  f"{len(std_dataset['test'])} test samples")

        return datasets

    def save_datasets(self, datasets, output_dir):
        """Safely save datasets"""

        os.makedirs(output_dir, exist_ok=True)
        for combo_name, dataset in datasets.items():
            save_path = os.path.join(output_dir, f'dataset_{combo_name}.pkl')  # Use .pkl extension

            # Save all necessary data
            safe_data = {
                'train': dataset['train'],
                'val': dataset['val'],
                'test': dataset['test'],
                'adj_list': dataset['adj_list'],  # Adjacency list
                'county_ids': dataset['county_ids'],  # Original ID list
                'id_to_idx': dataset['id_to_idx'],  # Mapping
                'idx_to_id': dataset['idx_to_id'],  # Reverse mapping
                'static_feat_matrix': dataset['static_feat_matrix'],
                'feature_dims': dataset['feature_dims'],
                'target_scaler': dataset['target_scaler'],
                'geo_adj': dataset.get('geo_adj', None)  # Add geo_adj
            }

            # Use pickle to save
            with open(save_path, 'wb') as f:
                pickle.dump(safe_data, f)
            print(f"Dataset '{combo_name}' has been safely saved to {save_path}")


# Example usage
if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, 'raw')

    # Use enhanced annual data
    annual_path = os.path.join(data_dir, 'yearly_features_enhanced.csv')
    monthly_path = os.path.join(data_dir, 'monthly_features.csv')
    daily_path = os.path.join(data_dir, 'day_features.csv')
    adj_list_path = os.path.join(data_dir, 'adjacency_list.csv')  # Adjacency list file
    rdls_path = os.path.join(data_dir, 'rdls.csv')
    yield_path = os.path.join(data_dir, 'yeild_1.csv')

    # Define six different feature combination configurations
    feature_combinations = [
        # 1. Original dataset: Use all original annual features
        ['annual_climate', 'annual_agri_inputs', 'annual_ndvi',
         'monthly_climate', 'monthly_ndvi', 'daily_climate'],
        # 2. Dataset with absolute correlation >0.2: Use selected 24 annual features
        ['annual_abs_02', 'monthly_climate', 'monthly_ndvi', 'daily_climate'],

        ['annual_abs_01', 'monthly_climate', 'monthly_ndvi', 'daily_climate'],
        # 6. Dataset with absolute correlation >0.3: Use selected 11 annual features
        ['annual_abs_03', 'monthly_climate', 'monthly_ndvi', 'daily_climate']
    ]

    processor = TemporalDataProcessor(
        annual_path=annual_path,
        monthly_path=monthly_path,
        daily_path=daily_path,
        adj_list_path=adj_list_path,  # Use adjacency list file
        rdls_path=rdls_path,
        yield_path=yield_path,
        feature_combinations=feature_combinations,
        hist_len=3
    )

    datasets = processor.create_datasets()
    print(f"Created datasets: {list(datasets.keys())}")

    # Save datasets
    output_dir = os.path.join(current_dir, 'processed_data')
    processor.save_datasets(datasets, output_dir)
    print(f"\nAll datasets have been saved to: {output_dir}")
