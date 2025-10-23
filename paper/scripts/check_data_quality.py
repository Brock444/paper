# -*- coding: utf-8 -*-
"""
数据质量检查脚本
"""

import pandas as pd
import os

def check_data_quality():
    """检查采集到的数据质量"""
    
    print("="*80)
    print("数据质量检查报告")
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
        daily_path = f'data/raw/stock_{symbol}/daily_price.csv'
        if os.path.exists(daily_path):
            df = pd.read_csv(daily_path)
            print(f"\n✅ 日线数据:")
            print(f"  记录数: {len(df)} 条")
            print(f"  时间范围: {df['日期'].min()} 至 {df['日期'].max()}")
            print(f"  缺失值: {df.isnull().sum().sum()} 个")
            print(f"  特征数: {len(df.columns)} 个")
            print(f"  特征: {list(df.columns)}")
        
        # 检查财务数据
        financial_path = f'data/raw/stock_{symbol}/financial.csv'
        if os.path.exists(financial_path):
            df = pd.read_csv(financial_path)
            print(f"\n✅ 财务数据:")
            print(f"  记录数: {len(df)} 条")
            print(f"  特征数: {len(df.columns)} 个")
            print(f"  时间范围: {[col for col in df.columns if col.startswith('202')]}")
        
        # 检查新闻数据
        news_path = f'data/raw/stock_{symbol}/news.csv'
        if os.path.exists(news_path):
            df = pd.read_csv(news_path)
            print(f"\n✅ 新闻数据:")
            print(f"  记录数: {len(df)} 条")
            print(f"  特征数: {len(df.columns)} 个")
            print(f"  特征: {list(df.columns)}")
            if '发布时间' in df.columns:
                print(f"  时间范围: {df['发布时间'].min()} 至 {df['发布时间'].max()}")
    
    # 检查行业数据
    print(f"\n{'#'*80}")
    print(f"行业数据")
    print(f"{'#'*80}")
    industry_path = 'data/raw/industry/game_industry.csv'
    if os.path.exists(industry_path):
        df = pd.read_csv(industry_path)
        print(f"\n✅ 游戏行业数据:")
        print(f"  记录数: {len(df)} 条")
        print(f"  特征数: {len(df.columns)} 个")
    
    # 检查宏观数据
    print(f"\n{'#'*80}")
    print(f"宏观数据")
    print(f"{'#'*80}")
    macro_path = 'data/raw/macro/hs300_index.csv'
    if os.path.exists(macro_path):
        df = pd.read_csv(macro_path)
        print(f"\n✅ 沪深300指数数据:")
        print(f"  记录数: {len(df)} 条")
        print(f"  特征数: {len(df.columns)} 个")
        if '日期' in df.columns:
            print(f"  时间范围: {df['日期'].min()} 至 {df['日期'].max()}")
    
    print("\n" + "="*80)
    print("数据质量检查完成！")
    print("="*80)

if __name__ == "__main__":
    check_data_quality()

