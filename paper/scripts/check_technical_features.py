# -*- coding: utf-8 -*-
"""
技术指标特征质量检查脚本
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class TechnicalFeaturesChecker:
    """技术指标特征检查器"""
    
    def __init__(self, features_dir='data/features'):
        self.features_dir = features_dir
        self.stock_names = {
            '002555': '三七互娱',
            '603444': '吉比特',
            '300418': '昆仑万维'
        }
    
    def check_features(self, symbol):
        """检查技术特征"""
        print(f"\n{'='*60}")
        print(f"检查 {symbol} ({self.stock_names[symbol]}) 的技术指标特征")
        print(f"{'='*60}")
        
        # 读取数据
        file_path = os.path.join(self.features_dir, f'stock_{symbol}', 'technical_features.csv')
        df = pd.read_csv(file_path)
        
        print(f"\n📁 数据基本信息：")
        print(f"   - 数据行数：{len(df)}")
        print(f"   - 特征列数：{len(df.columns) - 4}")  # 减去日期、代码、名称、收盘
        print(f"   - 时间范围：{df['日期'].min()} 至 {df['日期'].max()}")
        
        # 获取所有特征列
        feature_cols = [col for col in df.columns if col not in ['日期', '股票代码', '股票名称', '收盘']]
        
        # 缺失值统计
        print(f"\n📊 缺失值统计（Top 10）：")
        missing_stats = df[feature_cols].isnull().sum().sort_values(ascending=False)
        missing_pct = (missing_stats / len(df) * 100).head(10)
        
        for feature, pct in missing_pct.items():
            print(f"   {feature:<25} {pct:>6.2f}%")
        
        # 基本统计
        print(f"\n📈 特征统计（随机抽取5个）：")
        sample_features = np.random.choice(feature_cols, min(5, len(feature_cols)), replace=False)
        
        for feature in sample_features:
            stats = df[feature].describe()
            print(f"\n   {feature}:")
            print(f"      均值: {stats['mean']:.4f}")
            print(f"      标准差: {stats['std']:.4f}")
            print(f"      最小值: {stats['min']:.4f}")
            print(f"      最大值: {stats['max']:.4f}")
        
        # 相关性分析
        print(f"\n🔗 与收盘价相关性最高的5个特征：")
        correlations = df[feature_cols].corrwith(df['收盘']).abs().sort_values(ascending=False)
        
        for feature, corr in correlations.head(5).items():
            print(f"   {feature:<25} {corr:>6.4f}")
        
        return df
    
    def generate_summary_report(self, stock_codes):
        """生成汇总报告"""
        print(f"\n{'='*60}")
        print("技术指标特征 - 汇总报告")
        print(f"{'='*60}")
        
        all_stats = []
        
        for symbol in stock_codes:
            file_path = os.path.join(self.features_dir, f'stock_{symbol}', 'technical_features.csv')
            df = pd.read_csv(file_path)
            
            feature_cols = [col for col in df.columns if col not in ['日期', '股票代码', '股票名称', '收盘']]
            
            stats = {
                '股票代码': symbol,
                '股票名称': self.stock_names[symbol],
                '数据行数': len(df),
                '特征数量': len(feature_cols),
                '总缺失值': df[feature_cols].isnull().sum().sum(),
                '缺失率': f"{df[feature_cols].isnull().sum().sum() / (len(df) * len(feature_cols)) * 100:.2f}%",
                '时间起始': df['日期'].min(),
                '时间结束': df['日期'].max()
            }
            
            all_stats.append(stats)
        
        summary_df = pd.DataFrame(all_stats)
        print(f"\n{summary_df.to_string(index=False)}")
        
        print(f"\n✅ 所有股票技术指标特征质量检查完成！")
        
        return summary_df


def main():
    """主函数"""
    stock_codes = ['002555', '603444', '300418']
    
    checker = TechnicalFeaturesChecker()
    
    # 检查每只股票
    for symbol in stock_codes:
        checker.check_features(symbol)
    
    # 生成汇总报告
    checker.generate_summary_report(stock_codes)
    
    print("\n✨ 检查完毕！")


if __name__ == "__main__":
    main()

