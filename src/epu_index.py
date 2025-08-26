import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List
from pathlib import Path

class EPUIndex:
    """
    Economic Policy Uncertainty Index Calculator
    
    Replicates the Baker, Bloom, Davis (2016) methodology for creating
    an EPU index from newspaper articles.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize with newspaper articles dataframe
        
        Args:
            df: DataFrame with columns ['date', 'text_clean', 'article_id']
        """
        self.df = df.copy()
        self.word_dict = {
            "wirtschaft": ["wirtschaft", "wirtschaftlich"], 
            "politik": ["steuer", "wirtschaftspolitik", "regulierung", 
                       "ausgaben", "bundesbank", "ezb", "defizit", 
                       "haushalt", "haushaltsdefizit", "zentralbank"], 
            "unsicher": ["unsicher", "Unsicherheit"]
        }
        self.processed_df = None
        self.index_df = None
        
    def contains_words(self, column_name: str, words: Dict[str, List[str]]) -> pd.DataFrame:
        """
        Check if articles contain words from specified categories
        
        Args:
            column_name: Name of text column to search
            words: Dictionary mapping categories to word lists
            
        Returns:
            DataFrame with boolean columns for each word
        """
        df = self.df.copy()
        
        for category, word_list in words.items():
            df[f'{category}_match'] = False
            for word in word_list:
                df[word] = df[column_name].str.contains(word, case=False, na=False)
                df[f'{category}_match'] |= df[word]
        
        return df
    
    def filter_epu_articles(self) -> pd.DataFrame:
        """
        Filter articles that contain Economy, Policy, and Uncertainty terms
        
        Returns:
            Filtered DataFrame containing only EPU-relevant articles
        """
        df_with_words = self.contains_words("text_clean", self.word_dict)
        
        # Apply EPU criteria (all three categories must be present)
        epu_mask = (df_with_words['wirtschaft_match'] & 
                   df_with_words['politik_match'] & 
                   df_with_words['unsicher_match'])
        
        self.processed_df = df_with_words[epu_mask].copy()
        return self.processed_df
    
    def calculate_monthly_index(self) -> pd.DataFrame:
        """
        Calculate monthly EPU index values
        
        Returns:
            DataFrame with monthly EPU index values
        """
        if self.processed_df is None:
            self.filter_epu_articles()
        
        # Ensure date column is datetime
        self.df['date'] = pd.to_datetime(self.df['date'])
        self.processed_df['date'] = pd.to_datetime(self.processed_df['date'])
        
        # Create monthly periods
        self.df['month_year'] = self.df['date'].dt.to_period('M')
        self.processed_df['month_year'] = self.processed_df['date'].dt.to_period('M')
        
        # Count total articles per month
        monthly_total = self.df.groupby('month_year').size()
        
        # Count EPU articles per month  
        monthly_epu = self.processed_df.groupby('month_year').size()
        
        # Calculate raw index (EPU articles / Total articles)
        index_df = pd.DataFrame({
            'date': monthly_epu.index,
            'epu_count': monthly_epu.values,
            'total_count': monthly_total.reindex(monthly_epu.index).values
        })
        
        index_df['raw_index'] = index_df['epu_count'] / index_df['total_count']
        
        # Normalize (following Baker et al. methodology)
        std_val = index_df['raw_index'].std()
        normalized = index_df['raw_index'] / std_val
        mean_val = normalized.mean()
        index_df['epu_index'] = normalized * (100.0 / mean_val)
        
        self.index_df = index_df
        return index_df
    
    def plot_index(self, title: str = "Economic Policy Uncertainty Index", 
                   figsize: tuple = (12, 6)) -> None:
        """
        Plot the EPU index over time
        
        Args:
            title: Plot title
            figsize: Figure size tuple
        """
        if self.index_df is None:
            self.calculate_monthly_index()
        
        plt.figure(figsize=figsize, dpi=150)
        plt.plot(self.index_df['date'].astype(str), self.index_df['epu_index'])
        plt.title(title)
        plt.xlabel('Date')
        plt.ylabel('EPU Index (mean=100)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def compare_with_baker(self, baker_data: pd.DataFrame) -> pd.DataFrame:
        """
        Compare replication with original Baker et al. index
        
        Args:
            baker_data: DataFrame with Baker et al. EPU index
            
        Returns:
            DataFrame with both indices for comparison
        """
        if self.index_df is None:
            self.calculate_monthly_index()
        
        # Align dates and normalize both series
        comparison_df = pd.DataFrame()
        comparison_df['Our EPU'] = self.index_df.set_index('date')['epu_index']
        comparison_df['Baker EPU'] = baker_data
        
        # Remove any NaN rows
        comparison_df = comparison_df.dropna()
        
        return comparison_df
    
    def get_summary_stats(self) -> Dict:
        """
        Get summary statistics for the EPU index
        
        Returns:
            Dictionary with summary statistics
        """
        if self.index_df is None:
            self.calculate_monthly_index()
        
        return {
            'mean': self.index_df['epu_index'].mean(),
            'std': self.index_df['epu_index'].std(),
            'min': self.index_df['epu_index'].min(),
            'max': self.index_df['epu_index'].max(),
            'total_articles': self.df.shape[0],
            'epu_articles': self.processed_df.shape[0] if self.processed_df is not None else 0,
            'coverage_period': f"{self.df['date'].min()} to {self.df['date'].max()}"
        }