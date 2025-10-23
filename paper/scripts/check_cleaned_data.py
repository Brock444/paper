# -*- coding: utf-8 -*-
"""
清洗后数据质量检查脚本
"""

import pandas as pd
import os

def check_cleaned_data():
    """检查清洗后的数据质量"""
    
    print("="*80)
    print("清洗后数据质量检查报告")
    print("="*80)
    
    stock_codes = ['002555', '603444', '300418']
    stock_names = {
        '002555': '三七互娱',
        '603444': '吉比特',
        '300418': '昆仑万维'
    }
    
    for symbol in stock_codes:
        print(f"\n{'#'*80}")
        print(f"股票：{symbol} ({stock_names[symbol]})")
        print(f"{'#'*80}")
        
        # 检查日线数据
        daily_path = f'data/processed/stock_{symbol}/daily_price_cleaned.csv'
        if os.path.exists(daily_path):
            df = pd.read_csv(daily_path)
            print(f"\n✅ 日线数据:")
            print(f"  记录数: {len(df)} 条")
            print(f"  特征数: {len(df.columns)} 个")
            print(f"  缺失值: {df.isnull().sum().sum()} 个")
            print(f"  特征列表: {list(df.columns)}")
            
            # 检查异常值
            if '涨跌幅_异常' in df.columns:
                abnormal_count = df['涨跌幅_异常'].sum()
                if abnormal_count > 0:
                    print(f"  ⚠️  异常交易日: {abnormal_count} 个")
        
        # 检查财务数据
        financial_path = f'data/processed/stock_{symbol}/financial_cleaned.csv'
        if os.path.exists(financial_path):
            df = pd.read_csv(financial_path)
            print(f"\n✅ 财务数据:")
            print(f"  记录数: {len(df)} 条")
            print(f"  特征数: {len(df.columns)} 个")
            print(f"  指标数: {df['指标'].nunique()} 个")
            print(f"  时间范围: {df['报告期'].min()} 至 {df['报告期'].max()}")
            
            # 检查异常值
            if '异常值' in df.columns:
                abnormal_count = df['异常值'].sum()
                if abnormal_count > 0:
                    print(f"  ⚠️  异常值: {abnormal_count} 个")
        
        # 检查新闻数据
        news_path = f'data/processed/stock_{symbol}/news_cleaned.csv'
        if os.path.exists(news_path):
            df = pd.read_csv(news_path)
            print(f"\n✅ 新闻数据:")
            print(f"  记录数: {len(df)} 条")
            print(f"  特征数: {len(df.columns)} 个")
            print(f"  平均新闻长度: {df['新闻长度'].mean():.0f} 字")
            print(f"  特征列表: {list(df.columns)}")
    
    # 检查行业数据
    print(f"\n{'#'*80}")
    print(f"行业数据")
    print(f"{'#'*80}")
    industry_path = 'data/processed/industry/game_industry_cleaned.csv'
    if os.path.exists(industry_path):
        df = pd.read_csv(industry_path)
        print(f"\n✅ 游戏行业数据:")
        print(f"  记录数: {len(df)} 条")
        print(f"  特征数: {len(df.columns)} 个")
    
    # 检查宏观数据
    print(f"\n{'#'*80}")
    print(f"宏观数据")
    print(f"{'#'*80}")
    macro_path = 'data/processed/macro/hs300_index_cleaned.csv'
    if os.path.exists(macro_path):
        df = pd.read_csv(macro_path)
        print(f"\n✅ 沪深300指数数据:")
        print(f"  记录数: {len(df)} 条")
        print(f"  特征数: {len(df.columns)} 个")
        print(f"  时间范围: {df['date'].min()} 至 {df['date'].max()}")
    
    print("\n" + "="*80)
    print("清洗后数据质量检查完成！")
    print("="*80)

if __name__ == "__main__":
    check_cleaned_data()

