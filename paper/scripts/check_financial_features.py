# -*- coding: utf-8 -*-
"""
基本面特征质量检查脚本
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class FinancialFeaturesChecker:
    """基本面特征检查器"""
    
    def __init__(self, features_dir='data/features'):
        self.features_dir = features_dir
        self.stock_names = {
            '002555': '三七互娱',
            '603444': '吉比特',
            '300418': '昆仑万维'
        }
    
    def check_features(self, symbol):
        """检查基本面特征"""
        print(f"\n{'='*60}")
        print(f"检查 {symbol} ({self.stock_names[symbol]}) 的基本面特征")
        print(f"{'='*60}")
        
        # 读取数据
        file_path = os.path.join(self.features_dir, f'stock_{symbol}', 'financial_features.csv')
        df = pd.read_csv(file_path)
        
        print(f"\n📁 数据基本信息：")
        print(f"   - 数据行数：{len(df)}")
        print(f"   - 特征列数：{len(df.columns) - 3}")  # 减去报告期、代码、名称
        print(f"   - 时间范围：{df['报告期'].min()} 至 {df['报告期'].max()}")
        
        # 获取所有特征列
        feature_cols = [col for col in df.columns if col not in ['报告期', '股票代码', '股票名称']]
        
        # 缺失值统计
        print(f"\n📊 缺失值统计：")
        missing_stats = df[feature_cols].isnull().sum().sort_values(ascending=False)
        
        for feature, missing_count in missing_stats.items():
            pct = (missing_count / len(df)) * 100
            print(f"   {feature:<25} {missing_count:>3} ({pct:>5.1f}%)")
        
        # 基本统计
        print(f"\n📈 特征统计：")
        for feature in feature_cols:
            if df[feature].notna().sum() > 0:
                stats = df[feature].describe()
                print(f"\n   {feature}:")
                print(f"      均值: {stats['mean']:.4f}")
                print(f"      标准差: {stats['std']:.4f}")
                print(f"      最小值: {stats['min']:.4f}")
                print(f"      最大值: {stats['max']:.4f}")
                print(f"      非空值: {df[feature].notna().sum()}/{len(df)}")
        
        return df
    
    def generate_summary_report(self, stock_codes):
        """生成汇总报告"""
        print(f"\n{'='*60}")
        print("基本面特征 - 汇总报告")
        print(f"{'='*60}")
        
        all_stats = []
        
        for symbol in stock_codes:
            file_path = os.path.join(self.features_dir, f'stock_{symbol}', 'financial_features.csv')
            df = pd.read_csv(file_path)
            
            feature_cols = [col for col in df.columns if col not in ['报告期', '股票代码', '股票名称']]
            
            stats = {
                '股票代码': symbol,
                '股票名称': self.stock_names[symbol],
                '报告期数': len(df),
                '特征数量': len(feature_cols),
                '总缺失值': df[feature_cols].isnull().sum().sum(),
                '缺失率': f"{df[feature_cols].isnull().sum().sum() / (len(df) * len(feature_cols)) * 100:.2f}%",
                '时间起始': df['报告期'].min(),
                '时间结束': df['报告期'].max()
            }
            
            all_stats.append(stats)
        
        summary_df = pd.DataFrame(all_stats)
        print(f"\n{summary_df.to_string(index=False)}")
        
        print(f"\n✅ 所有股票基本面特征质量检查完成！")
        
        return summary_df
    
    def compare_stocks(self, stock_codes):
        """对比三只股票的基本面特征"""
        print(f"\n{'='*60}")
        print("三只股票基本面特征对比")
        print(f"{'='*60}")
        
        comparison_data = []
        
        for symbol in stock_codes:
            file_path = os.path.join(self.features_dir, f'stock_{symbol}', 'financial_features.csv')
            df = pd.read_csv(file_path)
            
            feature_cols = [col for col in df.columns if col not in ['报告期', '股票代码', '股票名称']]
            
            # 计算最新一期的指标
            latest_data = df.iloc[-1]
            
            stock_data = {
                '股票': self.stock_names[symbol],
                'ROE': latest_data.get('ROE', np.nan),
                'ROA': latest_data.get('ROA', np.nan),
                '毛利率': latest_data.get('gross_margin', np.nan),
                '速动比率': latest_data.get('quick_ratio', np.nan),
                '净利润增长率': latest_data.get('profit_growth_yoy', np.nan),
                '产权比率': latest_data.get('equity_ratio', np.nan)
            }
            
            comparison_data.append(stock_data)
        
        comparison_df = pd.DataFrame(comparison_data)
        print(f"\n{comparison_df.to_string(index=False)}")
        
        return comparison_df


def main():
    """主函数"""
    stock_codes = ['002555', '603444', '300418']
    
    checker = FinancialFeaturesChecker()
    
    # 检查每只股票
    for symbol in stock_codes:
        checker.check_features(symbol)
    
    # 生成汇总报告
    checker.generate_summary_report(stock_codes)
    
    # 对比分析
    checker.compare_stocks(stock_codes)
    
    print("\n✨ 检查完毕！")


if __name__ == "__main__":
    main()
