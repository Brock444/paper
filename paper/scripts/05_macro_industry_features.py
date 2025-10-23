# -*- coding: utf-8 -*-
"""
游戏行业股票宏观和行业特征工程
目标：从宏观数据和行业数据中提取特征
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

class MacroIndustryFeatureCalculator:
    """宏观和行业特征计算器"""
    
    def __init__(self, processed_dir='data/processed', features_dir='data/features'):
        """
        初始化宏观和行业特征计算器
        
        Args:
            processed_dir: 清洗后数据目录
            features_dir: 特征保存目录
        """
        self.processed_dir = processed_dir
        self.features_dir = features_dir
        
        # 创建输出目录
        os.makedirs(features_dir, exist_ok=True)
        
        self.stock_names = {
            '002555': '三七互娱',
            '603444': '吉比特',
            '300418': '昆仑万维'
        }
    
    def load_macro_data(self):
        """
        加载宏观数据
        
        Returns:
            hs300_df: 沪深300指数数据
        """
        print("  📊 加载宏观数据...")
        
        # 加载沪深300指数数据
        hs300_path = os.path.join(self.processed_dir, 'macro', 'hs300_index_cleaned.csv')
        hs300_df = pd.read_csv(hs300_path)
        hs300_df['date'] = pd.to_datetime(hs300_df['date'])
        
        print(f"    沪深300指数数据：{len(hs300_df)} 条记录")
        print(f"    时间范围：{hs300_df['date'].min()} 至 {hs300_df['date'].max()}")
        
        return hs300_df
    
    def load_industry_data(self):
        """
        加载行业数据
        
        Returns:
            industry_df: 游戏行业数据
        """
        print("  📊 加载行业数据...")
        
        # 加载游戏行业数据
        industry_path = os.path.join(self.processed_dir, 'industry', 'game_industry_cleaned.csv')
        industry_df = pd.read_csv(industry_path)
        
        print(f"    游戏行业数据：{len(industry_df)} 条记录")
        
        return industry_df
    
    def calculate_macro_features(self, hs300_df):
        """
        计算宏观经济特征
        
        指标：市场指数收益率、波动率、趋势指标等
        """
        print("  📊 计算宏观经济特征...")
        
        features = pd.DataFrame(index=hs300_df.index)
        
        # 1. 基础价格指标
        features['hs300_close'] = hs300_df['close']
        features['hs300_open'] = hs300_df['open']
        features['hs300_high'] = hs300_df['high']
        features['hs300_low'] = hs300_df['low']
        features['hs300_volume'] = hs300_df['volume']
        
        # 2. 收益率指标
        features['hs300_return_1d'] = hs300_df['close'].pct_change(1)
        features['hs300_return_5d'] = hs300_df['close'].pct_change(5)
        features['hs300_return_10d'] = hs300_df['close'].pct_change(10)
        features['hs300_return_20d'] = hs300_df['close'].pct_change(20)
        features['hs300_return_60d'] = hs300_df['close'].pct_change(60)
        
        # 3. 波动率指标
        features['hs300_volatility_5d'] = features['hs300_return_1d'].rolling(5).std() * np.sqrt(252)
        features['hs300_volatility_20d'] = features['hs300_return_1d'].rolling(20).std() * np.sqrt(252)
        features['hs300_volatility_60d'] = features['hs300_return_1d'].rolling(60).std() * np.sqrt(252)
        
        # 4. 移动平均线
        features['hs300_ma5'] = hs300_df['close'].rolling(5).mean()
        features['hs300_ma10'] = hs300_df['close'].rolling(10).mean()
        features['hs300_ma20'] = hs300_df['close'].rolling(20).mean()
        features['hs300_ma60'] = hs300_df['close'].rolling(60).mean()
        
        # 5. 价格位置指标
        features['hs300_price_ma5_ratio'] = hs300_df['close'] / features['hs300_ma5'] - 1
        features['hs300_price_ma20_ratio'] = hs300_df['close'] / features['hs300_ma20'] - 1
        features['hs300_price_ma60_ratio'] = hs300_df['close'] / features['hs300_ma60'] - 1
        
        # 6. 趋势指标
        features['hs300_ma5_ma20_ratio'] = features['hs300_ma5'] / features['hs300_ma20'] - 1
        features['hs300_ma20_ma60_ratio'] = features['hs300_ma20'] / features['hs300_ma60'] - 1
        
        # 7. 成交量指标
        features['hs300_volume_ma5'] = hs300_df['volume'].rolling(5).mean()
        features['hs300_volume_ma20'] = hs300_df['volume'].rolling(20).mean()
        features['hs300_volume_ratio'] = hs300_df['volume'] / features['hs300_volume_ma5']
        
        # 8. 市场情绪指标
        # 涨跌天数比例
        features['hs300_up_days_5d'] = (features['hs300_return_1d'] > 0).rolling(5).sum() / 5
        features['hs300_up_days_20d'] = (features['hs300_return_1d'] > 0).rolling(20).sum() / 20
        
        # 9. 相对强度指标
        # 相对于60日均线的强度
        features['hs300_relative_strength'] = (hs300_df['close'] - features['hs300_ma60']) / features['hs300_ma60']
        
        # 10. 市场风险指标
        # 最大回撤
        cummax = hs300_df['close'].cummax()
        drawdown = (hs300_df['close'] - cummax) / cummax
        features['hs300_max_drawdown_20d'] = drawdown.rolling(20).min()
        features['hs300_max_drawdown_60d'] = drawdown.rolling(60).min()
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_industry_features(self, industry_df):
        """
        计算行业特征
        
        指标：行业指数、行业估值、行业情绪等
        """
        print("  📊 计算行业特征...")
        
        features = pd.DataFrame()
        
        # 1. 行业基础指标
        if '最新价' in industry_df.columns:
            features['industry_price'] = industry_df['最新价'].iloc[0]
        if '涨跌幅' in industry_df.columns:
            features['industry_change_pct'] = industry_df['涨跌幅'].iloc[0]
        if '总市值' in industry_df.columns:
            features['industry_market_cap'] = industry_df['总市值'].iloc[0]
        if '换手率' in industry_df.columns:
            features['industry_turnover'] = industry_df['换手率'].iloc[0]
        
        # 2. 行业情绪指标
        if '上涨家数' in industry_df.columns and '下跌家数' in industry_df.columns:
            total_stocks = industry_df['上涨家数'].iloc[0] + industry_df['下跌家数'].iloc[0]
            if total_stocks > 0:
                features['industry_sentiment'] = industry_df['上涨家数'].iloc[0] / total_stocks
            else:
                features['industry_sentiment'] = 0.5
        
        # 3. 行业活跃度指标
        if '上涨家数' in industry_df.columns:
            features['industry_active_stocks'] = industry_df['上涨家数'].iloc[0]
        if '下跌家数' in industry_df.columns:
            features['industry_declining_stocks'] = industry_df['下跌家数'].iloc[0]
        
        # 4. 行业领涨股票
        if '领涨股票' in industry_df.columns:
            features['industry_leader'] = industry_df['领涨股票'].iloc[0]
        if '领涨股票-涨跌幅' in industry_df.columns:
            features['industry_leader_change'] = industry_df['领涨股票-涨跌幅'].iloc[0]
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_market_correlation_features(self, stock_df, hs300_df):
        """
        计算市场相关性特征
        
        指标：与大盘的相关性、相对表现等
        """
        print("  📊 计算市场相关性特征...")
        
        features = pd.DataFrame(index=stock_df.index)
        
        # 对齐数据（确保日期一致）
        stock_df['date'] = pd.to_datetime(stock_df['日期'])
        merged_df = pd.merge(stock_df, hs300_df, on='date', how='left')
        
        # 1. 相对收益率
        if '收盘' in stock_df.columns and 'close' in hs300_df.columns:
            stock_returns = stock_df['收盘'].pct_change()
            hs300_returns = merged_df['close'].pct_change()
            features['relative_return_1d'] = stock_returns - hs300_returns
            features['relative_return_5d'] = stock_returns.rolling(5).sum() - hs300_returns.rolling(5).sum()
            features['relative_return_20d'] = stock_returns.rolling(20).sum() - hs300_returns.rolling(20).sum()
        
        # 2. 相对强度
        if '收盘' in stock_df.columns and 'close' in hs300_df.columns:
            stock_price = stock_df['收盘']
            hs300_price = merged_df['close']
            features['relative_strength'] = stock_price / hs300_price
        
        # 3. 相关性指标
        if '收盘' in stock_df.columns and 'close' in hs300_df.columns:
            stock_returns = stock_df['收盘'].pct_change()
            hs300_returns = merged_df['close'].pct_change()
            features['correlation_20d'] = stock_returns.rolling(20).corr(hs300_returns)
            features['correlation_60d'] = stock_returns.rolling(60).corr(hs300_returns)
        
        # 4. Beta系数（简化版）
        if '收盘' in stock_df.columns and 'close' in hs300_df.columns:
            stock_returns = stock_df['收盘'].pct_change()
            hs300_returns = merged_df['close'].pct_change()
            # 计算滚动Beta
            covariance = stock_returns.rolling(60).cov(hs300_returns)
            hs300_variance = hs300_returns.rolling(60).var()
            features['beta_60d'] = covariance / hs300_variance
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_all_macro_industry_features(self, symbol):
        """
        计算所有宏观和行业特征
        
        Args:
            symbol: 股票代码
        """
        print(f"\n{'='*60}")
        print(f"计算 {symbol} ({self.stock_names[symbol]}) 的宏观和行业特征")
        print(f"{'='*60}")
        
        # 加载宏观数据
        hs300_df = self.load_macro_data()
        industry_df = self.load_industry_data()
        
        # 加载股票数据
        stock_path = os.path.join(self.processed_dir, f'stock_{symbol}', 'daily_price_cleaned.csv')
        stock_df = pd.read_csv(stock_path)
        stock_df['日期'] = pd.to_datetime(stock_df['日期'])
        
        print(f"    股票数据：{len(stock_df)} 条记录")
        
        # 计算各类特征
        all_features = []
        
        # 1. 宏观经济特征
        macro_features = self.calculate_macro_features(hs300_df)
        all_features.append(macro_features)
        
        # 2. 行业特征
        industry_features = self.calculate_industry_features(industry_df)
        # 将行业特征扩展到所有日期
        industry_features_expanded = pd.DataFrame(index=stock_df.index)
        if len(industry_features) > 0:
            for col in industry_features.columns:
                industry_features_expanded[col] = industry_features[col].iloc[0]
        all_features.append(industry_features_expanded)
        
        # 3. 市场相关性特征
        correlation_features = self.calculate_market_correlation_features(stock_df, hs300_df)
        all_features.append(correlation_features)
        
        # 合并所有特征
        macro_industry_features = pd.concat(all_features, axis=1)
        
        # 添加基础信息
        final_df = pd.DataFrame()
        final_df['日期'] = stock_df['日期']
        final_df['股票代码'] = symbol
        final_df['股票名称'] = self.stock_names[symbol]
        
        # 合并宏观行业指标
        final_df = pd.concat([final_df, macro_industry_features], axis=1)
        
        # 保存结果
        output_dir = os.path.join(self.features_dir, f'stock_{symbol}')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'macro_industry_features.csv')
        
        final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        print(f"\n{'='*60}")
        print(f"✅ 宏观和行业特征计算完成！")
        print(f"   总特征数：{len(macro_industry_features.columns)} 个")
        print(f"   保存路径：{output_path}")
        print(f"   数据行数：{len(final_df)} 行")
        print(f"{'='*60}")
        
        # 显示特征统计
        print(f"\n📊 特征统计：总特征数 {len(macro_industry_features.columns)} 个，数据行数 {len(macro_industry_features)} 行")
        
        return final_df
    
    def process_all_stocks(self, stock_codes):
        """
        处理所有股票
        
        Args:
            stock_codes: 股票代码列表
        """
        print("\n" + "="*60)
        print("开始批量计算宏观和行业特征")
        print("="*60)
        
        results = {}
        
        for symbol in stock_codes:
            result = self.calculate_all_macro_industry_features(symbol)
            results[symbol] = result
        
        print("\n" + "="*60)
        print("✅ 所有股票宏观和行业特征计算完成！")
        print("="*60)
        
        return results


def main():
    """主函数"""
    # 游戏行业三只股票
    stock_codes = ['002555', '603444', '300418']
    
    # 创建计算器
    calculator = MacroIndustryFeatureCalculator()
    
    # 计算所有股票的宏观和行业特征
    results = calculator.process_all_stocks(stock_codes)
    
    print("\n✨ 程序执行完毕！")


if __name__ == "__main__":
    main()
