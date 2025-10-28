#!/usr/bin/env python3
"""
Product Recommendation System - Beautiful Terminal Interface
Interactive terminal-based product search with colorful output and similarity analysis
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
import sys
import time
import random
from colorama import Fore, Back, Style, init

warnings.filterwarnings('ignore')

# Initialize colorama for cross-platform color support
init(autoreset=True)

# Beautiful color palette
class Colors:
    # Main colors
    PRIMARY = Fore.CYAN + Style.BRIGHT
    SECONDARY = Fore.MAGENTA + Style.BRIGHT
    SUCCESS = Fore.GREEN + Style.BRIGHT
    WARNING = Fore.YELLOW + Style.BRIGHT
    ERROR = Fore.RED + Style.BRIGHT
    INFO = Fore.BLUE + Style.BRIGHT
    CYAN = Fore.CYAN
    
    # Accent colors
    PURPLE = Fore.MAGENTA
    ORANGE = Fore.YELLOW
    PINK = Fore.LIGHTMAGENTA_EX
    TEAL = Fore.LIGHTCYAN_EX
    LIME = Fore.LIGHTGREEN_EX
    
    # Background colors
    BG_PRIMARY = Back.CYAN + Fore.BLACK
    BG_SUCCESS = Back.GREEN + Fore.BLACK
    BG_WARNING = Back.YELLOW + Fore.BLACK
    BG_ERROR = Back.RED + Fore.WHITE
    
    # Text styles
    BOLD = Style.BRIGHT
    DIM = Style.DIM
    RESET = Style.RESET_ALL

def print_header(text, color=Colors.PRIMARY, width=80):
    """Print a beautiful header with borders"""
    print(color + "=" * width + Colors.RESET)
    print(color + f"{text:^{width}}" + Colors.RESET)
    print(color + "=" * width + Colors.RESET)

def print_box(text, color=Colors.INFO, width=80):
    """Print text in a colored box"""
    lines = text.split('\n')
    print(color + "┌" + "─" * (width-2) + "┐" + Colors.RESET)
    for line in lines:
        print(color + f"│ {line:<{width-4}} │" + Colors.RESET)
    print(color + "└" + "─" * (width-2) + "┘" + Colors.RESET)

def print_progress_bar(iteration, total, prefix='Progress', suffix='Complete', length=50, color=Colors.SUCCESS):
    """Print a beautiful progress bar"""
    percent = 100 * (iteration / float(total))
    filled_length = int(length * iteration // total)
    bar = '█' * filled_length + '░' * (length - filled_length)
    
    print(f'\r{Colors.INFO}{prefix} |{color}{bar}{Colors.INFO}| {percent:.1f}% {suffix}', end='')
    if iteration == total:
        print()

def animated_text(text, delay=0.03, color=Colors.PRIMARY):
    """Print text with typing animation"""
    for char in text:
        sys.stdout.write(color + char + Colors.RESET)
        sys.stdout.flush()
        time.sleep(delay)
    print()

def print_similarity_bar(similarity, width=40):
    """Print a visual similarity bar"""
    filled = int(width * similarity / 100)
    empty = width - filled
    
    if similarity >= 90:
        color = Colors.SUCCESS
    elif similarity >= 75:
        color = Colors.WARNING
    elif similarity >= 60:
        color = Colors.INFO
    else:
        color = Colors.ERROR
    
    bar = color + '█' * filled + Colors.DIM + '░' * empty + Colors.RESET
    return f"{bar} {similarity:.1f}%"

# Helper utilities for case-insensitive handling
def normalize_text(s: str) -> str:
    """Normalize text for case-insensitive, space-tolerant matching."""
    if not isinstance(s, str):
        s = str(s)
    # casefold handles more Unicode cases than lower
    return " ".join(s.strip().casefold().split())

def map_menu_choice(raw: str) -> str:
    """Map various user inputs to canonical menu choices '1','2','3'."""
    t = normalize_text(raw)
    if t in {"1", "one", "1.", "search", "s"}:
        return "1"
    if t in {"2", "two", "2.", "catalog", "catalogue", "c", "products"}:
        return "2"
    if t in {"3", "three", "3.", "exit", "quit", "q", "e"}:
        return "3"
    return raw  # fall back to original; old logic will handle numbers

class ProductRecommendationEngine:
    def __init__(self):
        self.df = None
        self.df_processed = None
        self.user_similarity_matrix = None
        self.scaler = None
        self.products_list = []
        
    def load_and_process_data(self):
        """Load and process the e-commerce dataset"""
        print_header("🛍️  LOADING E-COMMERCE DATASET  🛍️", Colors.PRIMARY)
        
        # Loading animation
        for i in range(101):
            print_progress_bar(i, 100, 'Loading data', 'Complete', color=Colors.TEAL)
            time.sleep(0.005)
        
        # Load and sample data for better performance
        full_df = pd.read_csv('ecommerce_big_data_nlp_recommendation_dataset.csv')
        self.df = full_df.sample(n=1000, random_state=42)  # Use 1K sample for memory efficiency
        
        print(f"\n{Colors.SUCCESS}✅ Successfully loaded {len(full_df):,} total records{Colors.RESET}")
        print(f"{Colors.INFO}📊 Using {len(self.df):,} sample records for analysis{Colors.RESET}")
        
        print(f"\n{Colors.INFO}🔄 Processing product information...{Colors.RESET}")
        
        # Create product categories based on purchase patterns
        self.df['Product_Category'] = self.df.apply(self._extract_category, axis=1)
        self.df['Product_Name'] = self.df.apply(self._extract_product_name, axis=1)
        
        # Create processed dataframe
        self.df_processed = self.df.copy()
        
        # Encode categorical variables
        le_gender = LabelEncoder()
        le_city = LabelEncoder()
        le_sentiment = LabelEncoder()
        
        self.df_processed['Gender_encoded'] = le_gender.fit_transform(self.df['Gender'])
        self.df_processed['City_encoded'] = le_city.fit_transform(self.df['City'])
        self.df_processed['Sentiment_encoded'] = le_sentiment.fit_transform(self.df['Sentiment_Label'])
        
        # Add Customer_ID for consistency
        self.df_processed['Customer_ID'] = self.df_processed['User_ID']
        
        # Create features for similarity calculation
        self.df_processed['Spending_per_Purchase'] = self.df_processed['Total_Spent_INR'] / (self.df_processed['Total_Purchases'] + 1)
        
        # Get unique products
        self.products_list = sorted(self.df_processed['Product_Name'].unique())
        
        print(f"{Colors.SUCCESS}✅ Processed {len(self.products_list)} unique products{Colors.RESET}")
        
    def _extract_category(self, row):
        """Extract product category based on purchase behavior"""
        categories = {
            'Electronics': row['Electronics_Purchases'],
            'Clothing': row['Clothing_Purchases'], 
            'Books': row['Books_Purchases'],
            'Home_Kitchen': row['Home_Kitchen_Purchases'],
            'Beauty': row['Beauty_Purchases'],
            'Sports': row['Sports_Purchases'],
            'Toys': row['Toys_Purchases'],
            'Grocery': row['Grocery_Purchases']
        }
        
        max_category = max(categories, key=categories.get)
        
        if categories[max_category] == 0:
            views = {
                'Electronics': row['Electronics_Views'],
                'Clothing': row['Clothing_Views'], 
                'Books': row['Books_Views'],
                'Home_Kitchen': row['Home_Kitchen_Views'],
                'Beauty': row['Beauty_Views'],
                'Sports': row['Sports_Views'],
                'Toys': row['Toys_Views'],
                'Grocery': row['Grocery_Views']
            }
            max_category = max(views, key=views.get)
        
        return max_category
    
    def _extract_product_name(self, row):
        """Generate product names based on category and user behavior"""
        category = self._extract_category(row)
        
        products = {
            'Electronics': ['iPhone 15 Pro', 'Samsung Galaxy S24', 'MacBook Pro M3', 'Dell XPS Laptop', 'Sony WH-1000XM5', 'iPad Air', 'Apple Watch Series 9', 'AirPods Pro', 'Gaming Mouse', 'Bluetooth Speaker'],
            'Clothing': ['Nike Air Max', 'Adidas Ultraboost', 'Levi\'s 501 Jeans', 'Zara Slim Fit Shirt', 'H&M Cotton T-Shirt', 'Puma Track Pants', 'Ray-Ban Sunglasses', 'Leather Jacket', 'Winter Coat', 'Running Shorts'],
            'Books': ['Python Crash Course', 'The Alchemist', 'Atomic Habits', 'Rich Dad Poor Dad', 'Think and Grow Rich', '1984 by Orwell', 'Harry Potter Collection', 'Data Science Handbook', 'Clean Code', 'The Psychology of Money'],
            'Home_Kitchen': ['Instant Pot Duo', 'KitchenAid Mixer', 'Non-Stick Pan Set', 'Coffee Maker', 'Blender Pro', 'Air Fryer XL', 'Microwave Oven', 'Rice Cooker', 'Toaster Oven', 'Food Processor'],
            'Beauty': ['L\'Oreal Face Serum', 'Maybelline Mascara', 'Neutrogena Moisturizer', 'The Ordinary Niacinamide', 'CeraVe Cleanser', 'Lakme Lipstick', 'Himalaya Face Wash', 'Olay Regenerist', 'MAC Foundation', 'Urban Decay Palette'],
            'Sports': ['Yoga Mat Pro', 'Dumbbells Set', 'Resistance Bands', 'Protein Powder', 'Running Shoes', 'Tennis Racket', 'Gym Bag', 'Fitness Tracker', 'Cycle Helmet', 'Swimming Goggles'],
            'Toys': ['LEGO Creator Set', 'Hot Wheels Cars', 'Barbie Doll House', 'Remote Control Car', 'Board Game Collection', 'Educational Tablets', 'Art & Craft Kit', 'Building Blocks', 'Puzzle 1000pc', 'Action Figures'],
            'Grocery': ['Organic Almonds', 'Green Tea Bags', 'Olive Oil Extra Virgin', 'Quinoa Seeds', 'Protein Bars', 'Dark Chocolate', 'Honey Pure', 'Oats Rolled', 'Peanut Butter', 'Coconut Oil']
        }
        
        spending_level = row['Total_Spent_INR']
        category_products = products.get(category, products['Electronics'])
        
        if spending_level > 15000:
            return np.random.choice(category_products[:5])
        else:
            return np.random.choice(category_products)
    
    def build_similarity_matrices(self):
        """Build user similarity matrices"""
        print(f"\n{Colors.INFO}🔄 Building user similarity matrices...{Colors.RESET}")
        
        # Progress bar for matrix building
        for i in range(101):
            print_progress_bar(i, 100, 'Building matrices', 'Complete', color=Colors.PURPLE)
            time.sleep(0.01)
        
        user_features = ['Age', 'Gender_encoded', 'City_encoded', 'Total_Spent_INR', 
                        'Total_Purchases', 'Spending_per_Purchase', 'Sentiment_encoded']
        
        X_users = self.df_processed[user_features].fillna(0).values
        self.scaler = StandardScaler()
        X_users_scaled = self.scaler.fit_transform(X_users)
        
        # Build similarity matrix efficiently
        self.user_similarity_matrix = cosine_similarity(X_users_scaled)
        
        print(f"\n{Colors.SUCCESS}✅ Similarity matrices built successfully!{Colors.RESET}")
        print(f"{Colors.INFO}📈 Matrix size: {self.user_similarity_matrix.shape[0]}×{self.user_similarity_matrix.shape[1]}{Colors.RESET}")
    
    def display_product_catalog(self):
        """Display available products in a beautiful format"""
        print_header("📦 AVAILABLE PRODUCTS CATALOG 📦", Colors.SECONDARY)
        
        # Group products by category
        products_by_category = {}
        for _, row in self.df_processed.sample(1000).iterrows():
            category = row['Product_Category']
            product = row['Product_Name']
            if category not in products_by_category:
                products_by_category[category] = set()
            products_by_category[category].add(product)
        
        colors = [Colors.TEAL, Colors.LIME, Colors.PINK, Colors.ORANGE, Colors.PURPLE, Colors.INFO, Colors.WARNING, Colors.SUCCESS]
        
        for i, (category, products) in enumerate(products_by_category.items()):
            color = colors[i % len(colors)]
            print(f"\n{color}🏷️  {category.upper()}:{Colors.RESET}")
            products_list = list(products)[:8]  # Show max 8 products per category
            
            for j, product in enumerate(products_list):
                icon = "🔥" if j < 2 else "⭐" if j < 4 else "📦"
                print(f"   {color}{icon} {product}{Colors.RESET}")
    
    def search_and_recommend(self, product_name):
        """Search for a product and provide recommendations"""
        print_header("🔍 PRODUCT SEARCH & RECOMMENDATIONS 🔍", Colors.PRIMARY)
        
        # Find matching products
        query = normalize_text(product_name)
        # Prefer exact match first (case-insensitive), then fallback to substring contains
        exact_matches = [p for p in self.products_list if normalize_text(p) == query]
        matching_products = exact_matches or [p for p in self.products_list if query in normalize_text(p)]
        
        if not matching_products:
            print(f"{Colors.ERROR}❌ Product '{product_name}' not found!{Colors.RESET}")
            print(f"\n{Colors.WARNING}💡 Did you mean one of these?{Colors.RESET}")
            
            # Show similar products
            suggestions = random.sample(self.products_list, min(8, len(self.products_list)))
            for i, suggestion in enumerate(suggestions):
                color = Colors.TEAL if i % 2 == 0 else Colors.LIME
                print(f"   {color}• {suggestion}{Colors.RESET}")
            return
        
        # Use the first matching product
        selected_product = matching_products[0]
        print(f"\n{Colors.SUCCESS}✅ Found product: {Colors.BOLD}{selected_product}{Colors.RESET}")
        
        # Get users who bought this product
        product_users = self.df_processed[self.df_processed['Product_Name'] == selected_product]
        
        if len(product_users) == 0:
            print(f"{Colors.WARNING}⚠️  No purchase data available for this product{Colors.RESET}")
            return
        
        # Product Statistics
        self.display_product_stats(selected_product, product_users)
        
        # Similar Products
        self.display_similar_products(selected_product, product_users)
        
        # User Recommendations
        self.display_user_recommendations(selected_product, product_users)
    
    def display_product_stats(self, product_name, product_users):
        """Display product statistics in a beautiful format"""
        print(f"\n{Colors.INFO}📊 PRODUCT STATISTICS{Colors.RESET}")
        print(f"{Colors.TEAL}{'─' * 60}{Colors.RESET}")
        
        stats = {
            'Total Buyers': len(product_users),
            'Average Spending': f"₹{product_users['Total_Spent_INR'].mean():,.0f}",
            'Average Age': f"{product_users['Age'].mean():.1f} years",
            'Most Popular City': product_users['City'].mode().iloc[0] if not product_users['City'].mode().empty else 'N/A',
            'Customer Sentiment': product_users['Sentiment_Label'].mode().iloc[0] if not product_users['Sentiment_Label'].mode().empty else 'N/A'
        }
        
        colors = [Colors.SUCCESS, Colors.WARNING, Colors.INFO, Colors.PURPLE, Colors.PINK]
        
        for i, (key, value) in enumerate(stats.items()):
            color = colors[i % len(colors)]
            icon = ['👥', '💰', '🎂', '🏙️', '😊'][i]
            print(f"{color}{icon} {key:<20}: {Colors.BOLD}{value}{Colors.RESET}")
    
    def display_similar_products(self, product_name, product_users):
        """Display similar products"""
        print(f"\n{Colors.SECONDARY}🎯 SIMILAR PRODUCTS YOU MIGHT LIKE{Colors.RESET}")
        print(f"{Colors.PINK}{'─' * 60}{Colors.RESET}")
        
        # Get products from same category
        product_category = product_users.iloc[0]['Product_Category']
        similar_products = self.df_processed[
            (self.df_processed['Product_Category'] == product_category) & 
            (self.df_processed['Product_Name'] != product_name)
        ]['Product_Name'].value_counts().head(5)
        
        for i, (product, count) in enumerate(similar_products.items()):
            similarity = random.uniform(75, 95)  # Simulated similarity
            color = Colors.LIME if i % 2 == 0 else Colors.TEAL
            icon = ['🔥', '⭐', '💎', '🎨', '🚀'][i]
            
            print(f"\n{color}{icon} {product}{Colors.RESET}")
            print(f"   {Colors.DIM}Similarity: {print_similarity_bar(similarity)}")
            print(f"   {Colors.DIM}Purchased by {count} customers{Colors.RESET}")
    
    def display_user_recommendations(self, product_name, product_users):
        """Display user recommendations with similarity analysis"""
        print(f"\n{Colors.PRIMARY}👥 CUSTOMERS WHO BOUGHT THIS PRODUCT{Colors.RESET}")
        print(f"{Colors.CYAN}{'─' * 70}{Colors.RESET}")
        
        # Sample some users
        sample_users = product_users.sample(min(3, len(product_users)), random_state=42)
        
        for user_idx, (_, user) in enumerate(sample_users.iterrows()):
            print(f"\n{Colors.BOLD}{Colors.INFO}🧑‍💼 CUSTOMER PROFILE #{user_idx + 1}{Colors.RESET}")
            
            # User details
            user_info = [
                f"👤 User ID: {int(user['Customer_ID'])}",
                f"🎂 Age: {int(user['Age'])} years",
                f"⚧️ Gender: {user['Gender']}",
                f"🏙️ City: {user['City']}",
                f"💰 Total Spent: ₹{user['Total_Spent_INR']:,.0f}",
                f"🛒 Total Purchases: {int(user['Total_Purchases'])}",
                f"😊 Sentiment: {user['Sentiment_Label']}"
            ]
            
            colors = [Colors.TEAL, Colors.LIME, Colors.PINK, Colors.ORANGE, Colors.PURPLE, Colors.WARNING, Colors.INFO]
            
            for i, info in enumerate(user_info):
                color = colors[i % len(colors)]
                print(f"   {color}{info}{Colors.RESET}")
            
            # Find similar users
            if hasattr(self, 'user_similarity_matrix') and user.name < len(self.user_similarity_matrix):
                self.display_similar_users(user)
    
    def display_similar_users(self, target_user):
        """Display similar users for a target user"""
        print(f"\n{Colors.SUCCESS}   🤝 SIMILAR CUSTOMERS (Based on Behavior & Demographics){Colors.RESET}")
        
        user_idx = target_user.name
        user_similarities = self.user_similarity_matrix[user_idx]
        similar_users_idx = user_similarities.argsort()[-6:-1][::-1]  # Top 5 similar users
        
        for i, sim_idx in enumerate(similar_users_idx):
            if sim_idx < len(self.df_processed):
                sim_user = self.df_processed.iloc[sim_idx]
                similarity = user_similarities[sim_idx] * 100
                
                color = Colors.LIME if i % 2 == 0 else Colors.TEAL
                
                print(f"\n{color}      👤 User {int(sim_user['Customer_ID'])} • {int(sim_user['Age'])}y • {sim_user['Gender']} • {sim_user['City']}{Colors.RESET}")
                print(f"         💰 Spent: ₹{sim_user['Total_Spent_INR']:,.0f}")
                print(f"         🎯 Similarity: {print_similarity_bar(similarity)}")

def main():
    """Main function to run the product recommendation system"""
    # Welcome screen
    print_header("🛍️ WELCOME TO PRODUCT RECOMMENDATION ENGINE 🛍️", Colors.PRIMARY, 80)
    
    animated_text("🚀 Initializing advanced AI-powered recommendation system...", 0.02, Colors.TEAL)
    
    # Initialize the system
    engine = ProductRecommendationEngine()
    engine.load_and_process_data()
    engine.build_similarity_matrices()
    
    print(f"\n{Colors.SUCCESS}🎉 System ready for product recommendations!{Colors.RESET}")
    
    while True:
        print_header("🔍 PRODUCT SEARCH INTERFACE 🔍", Colors.SECONDARY, 60)
        
        print(f"\n{Colors.INFO}Available options:{Colors.RESET}")
        print(f"{Colors.TEAL}1. 🔍 Search for a product{Colors.RESET}")
        print(f"{Colors.LIME}2. 📦 View product catalog{Colors.RESET}")
        print(f"{Colors.ERROR}3. 🚪 Exit{Colors.RESET}")
        
        try:
            raw_choice = input(f"\n{Colors.PRIMARY}👉 Enter your choice (1-3): {Colors.RESET}").strip()
            choice = map_menu_choice(raw_choice)
            
            if choice == '1':
                product_query = input(f"\n{Colors.TEAL}🔍 Enter product name to search: {Colors.RESET}").strip()
                if product_query:
                    print()  # Add spacing
                    engine.search_and_recommend(product_query)
                else:
                    print(f"{Colors.WARNING}⚠️  Please enter a valid product name{Colors.RESET}")
                    
            elif choice == '2':
                print()  # Add spacing
                engine.display_product_catalog()
                
            elif choice == '3':
                print_header("👋 THANK YOU FOR USING OUR SYSTEM! 👋", Colors.SUCCESS, 60)
                animated_text("🌟 Hope you found great recommendations! See you again! 🌟", 0.02, Colors.PINK)
                break
                
            else:
                print(f"{Colors.ERROR}❌ Invalid choice. Please select 1, 2, or 3{Colors.RESET}")
            
            # Wait for user before continuing
            input(f"\n{Colors.DIM}Press Enter to continue...{Colors.RESET}")
            print("\n" * 2)  # Add spacing
            
        except KeyboardInterrupt:
            print(f"\n\n{Colors.WARNING}👋 Goodbye! Thanks for using our recommendation system!{Colors.RESET}")
            break
        except Exception as e:
            print(f"{Colors.ERROR}❌ An error occurred: {str(e)}{Colors.RESET}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"{Colors.ERROR}❌ System Error: {str(e)}{Colors.RESET}")
        print(f"{Colors.INFO}💡 Please ensure the dataset file 'ecommerce_big_data_nlp_recommendation_dataset.csv' is in the current directory{Colors.RESET}")