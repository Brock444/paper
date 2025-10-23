# -*- coding: utf-8 -*-
"""
游戏行业股票数据清洗脚本
目标：清洗和预处理原始数据，为特征工程做准备
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DataCleaner:
    """数据清洗器"""
    
    def __init__(self, raw_dir='data/raw', processed_dir='data/processed'):
        """
        初始化数据清洗器
        
        Args:
            raw_dir: 原始数据目录
            processed_dir: 清洗后数据保存目录
        """
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        
        # 创建输出目录
        os.makedirs(processed_dir, exist_ok=True)
        
        self.stock_names = {
            '002555': '三七互娱',
            '603444': '吉比特',
            '300418': '昆仑万维'
        }
    
    def clean_daily_price(self, symbol):
        """
        清洗日线数据
        
        清洗步骤：
        1. 删除重复数据
        2. 处理缺失值（前向填充）
        3. 数据类型转换
        4. 异常值检测（涨跌幅超过20%）
        5. 数据排序
        """
        print(f"\n{'='*60}")
        print(f"清洗 {symbol} ({self.stock_names[symbol]}) 的日线数据...")
        print(f"{'='*60}")
        
        try:
            # 读取原始数据
            file_path = os.path.join(self.raw_dir, f'stock_{symbol}', 'daily_price.csv')
            df = pd.read_csv(file_path)
            
            print(f"原始数据：{len(df)} 条记录")
            
            # 1. 删除重复数据
            before_dedup = len(df)
            df = df.drop_duplicates(subset=['日期'])
            after_dedup = len(df)
            if before_dedup != after_dedup:
                print(f"✅ 删除重复数据：{before_dedup - after_dedup} 条")
            
            # 2. 数据类型转换
            df['日期'] = pd.to_datetime(df['日期'])
            
            # 确保数值列为float类型
            numeric_cols = ['开盘', '收盘', '最高', '最低', '成交量', '成交额', 
                          '振幅', '涨跌幅', '涨跌额', '换手率']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 3. 处理缺失值（前向填充）
            missing_before = df[numeric_cols].isnull().sum().sum()
            df[numeric_cols] = df[numeric_cols].fillna(method='ffill')
            missing_after = df[numeric_cols].isnull().sum().sum()
            if missing_before > 0:
                print(f"✅ 处理缺失值：{missing_before - missing_after} 个")
            
            # 4. 异常值检测（涨跌幅超过20%）
            df['涨跌幅_异常'] = (df['涨跌幅'] > 20) | (df['涨跌幅'] < -20)
            abnormal_count = df['涨跌幅_异常'].sum()
            if abnormal_count > 0:
                print(f"⚠️  检测到异常值：{abnormal_count} 个交易日涨跌幅超过20%")
                print(f"   异常日期：{df[df['涨跌幅_异常']]['日期'].tolist()[:5]}...")
            
            # 5. 数据排序
            df = df.sort_values('日期').reset_index(drop=True)
            
            # 6. 添加辅助特征
            df['年份'] = df['日期'].dt.year
            df['月份'] = df['日期'].dt.month
            df['星期'] = df['日期'].dt.dayofweek
            
            # 保存清洗后的数据
            save_path = os.path.join(self.processed_dir, f'stock_{symbol}', 'daily_price_cleaned.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 清洗完成：{len(df)} 条记录")
            print(f"   时间范围：{df['日期'].min()} 至 {df['日期'].max()}")
            print(f"   特征数量：{len(df.columns)} 个")
            
            return df
            
        except Exception as e:
            print(f"❌ 清洗失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def clean_financial_data(self, symbol):
        """
        清洗财务数据
        
        清洗步骤：
        1. 删除重复数据
        2. 处理缺失值（中位数填充）
        3. 异常值处理（3σ原则）
        4. 数据转置（将季度数据转换为时间序列）
        """
        print(f"\n{'='*60}")
        print(f"清洗 {symbol} ({self.stock_names[symbol]}) 的财务数据...")
        print(f"{'='*60}")
        
        try:
            # 读取原始数据
            file_path = os.path.join(self.raw_dir, f'stock_{symbol}', 'financial.csv')
            df = pd.read_csv(file_path)
            
            print(f"原始数据：{len(df)} 条记录")
            
            # 1. 删除重复数据
            before_dedup = len(df)
            df = df.drop_duplicates()
            after_dedup = len(df)
            if before_dedup != after_dedup:
                print(f"✅ 删除重复数据：{before_dedup - after_dedup} 条")
            
            # 2. 数据转置 - 将季度数据转换为时间序列
            # 获取所有日期列（以202开头）
            date_cols = [col for col in df.columns if col.startswith('202')]
            
            # 转置数据
            financial_ts = []
            for _, row in df.iterrows():
                indicator_name = row['指标']
                for date_col in date_cols:
                    financial_ts.append({
                        '报告期': date_col,
                        '指标': indicator_name,
                        '选项': row['选项'],
                        '数值': row[date_col]
                    })
            
            df_ts = pd.DataFrame(financial_ts)
            
            # 3. 处理缺失值
            # 将数值列转换为数值类型
            df_ts['数值'] = pd.to_numeric(df_ts['数值'], errors='coerce')
            
            # 按指标分组，使用中位数填充缺失值
            df_ts['数值'] = df_ts.groupby('指标')['数值'].transform(
                lambda x: x.fillna(x.median())
            )
            
            missing_count = df_ts['数值'].isnull().sum()
            if missing_count > 0:
                print(f"⚠️  仍有 {missing_count} 个缺失值无法填充")
            
            # 4. 异常值处理（3σ原则）
            numeric_values = df_ts['数值'].dropna()
            if len(numeric_values) > 0:
                mean = numeric_values.mean()
                std = numeric_values.std()
                
                # 标记异常值（但保留数据）
                df_ts['异常值'] = (df_ts['数值'] < mean - 3*std) | (df_ts['数值'] > mean + 3*std)
                abnormal_count = df_ts['异常值'].sum()
                if abnormal_count > 0:
                    print(f"⚠️  检测到异常值：{abnormal_count} 个（使用3σ原则）")
            
            # 5. 数据排序
            df_ts = df_ts.sort_values(['报告期', '指标']).reset_index(drop=True)
            
            # 保存清洗后的数据
            save_path = os.path.join(self.processed_dir, f'stock_{symbol}', 'financial_cleaned.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df_ts.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 清洗完成：{len(df_ts)} 条记录")
            print(f"   时间范围：{df_ts['报告期'].min()} 至 {df_ts['报告期'].max()}")
            print(f"   指标数量：{df_ts['指标'].nunique()} 个")
            
            return df_ts
            
        except Exception as e:
            print(f"❌ 清洗失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def clean_news_data(self, symbol):
        """
        清洗新闻数据
        
        清洗步骤：
        1. 删除重复新闻
        2. 处理缺失值
        3. 过滤过短的新闻
        4. 时间格式转换
        """
        print(f"\n{'='*60}")
        print(f"清洗 {symbol} ({self.stock_names[symbol]}) 的新闻数据...")
        print(f"{'='*60}")
        
        try:
            # 读取原始数据
            file_path = os.path.join(self.raw_dir, f'stock_{symbol}', 'news.csv')
            df = pd.read_csv(file_path)
            
            print(f"原始数据：{len(df)} 条新闻")
            
            # 1. 删除重复新闻
            before_dedup = len(df)
            df = df.drop_duplicates(subset=['新闻标题'])
            after_dedup = len(df)
            if before_dedup != after_dedup:
                print(f"✅ 删除重复新闻：{before_dedup - after_dedup} 条")
            
            # 2. 处理缺失值
            df['新闻内容'] = df['新闻内容'].fillna('')
            df['关键词'] = df['关键词'].fillna('')
            
            # 3. 过滤过短的新闻（内容少于50字）
            before_filter = len(df)
            df = df[df['新闻内容'].str.len() > 50]
            after_filter = len(df)
            if before_filter != after_filter:
                print(f"✅ 过滤过短新闻：{before_filter - after_filter} 条")
            
            # 4. 时间格式转换
            if '发布时间' in df.columns:
                df['发布时间'] = pd.to_datetime(df['发布时间'], errors='coerce')
            
            # 5. 添加文本长度特征
            df['新闻长度'] = df['新闻内容'].str.len()
            df['标题长度'] = df['新闻标题'].str.len()
            
            # 6. 数据排序
            if '发布时间' in df.columns:
                df = df.sort_values('发布时间').reset_index(drop=True)
            else:
                df = df.reset_index(drop=True)
            
            # 保存清洗后的数据
            save_path = os.path.join(self.processed_dir, f'stock_{symbol}', 'news_cleaned.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 清洗完成：{len(df)} 条新闻")
            if '发布时间' in df.columns:
                print(f"   时间范围：{df['发布时间'].min()} 至 {df['发布时间'].max()}")
            print(f"   平均新闻长度：{df['新闻长度'].mean():.0f} 字")
            print(f"   特征数量：{len(df.columns)} 个")
            
            return df
            
        except Exception as e:
            print(f"❌ 清洗失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def clean_industry_data(self):
        """
        清洗行业数据
        """
        print(f"\n{'='*60}")
        print(f"清洗游戏行业数据...")
        print(f"{'='*60}")
        
        try:
            # 读取原始数据
            file_path = os.path.join(self.raw_dir, 'industry', 'game_industry.csv')
            df = pd.read_csv(file_path)
            
            print(f"原始数据：{len(df)} 条记录")
            
            # 数据清洗
            df = df.drop_duplicates()
            
            # 保存清洗后的数据
            save_path = os.path.join(self.processed_dir, 'industry', 'game_industry_cleaned.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 清洗完成：{len(df)} 条记录")
            print(f"   特征数量：{len(df.columns)} 个")
            
            return df
            
        except Exception as e:
            print(f"❌ 清洗失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def clean_macro_data(self):
        """
        清洗宏观数据
        """
        print(f"\n{'='*60}")
        print(f"清洗宏观经济数据...")
        print(f"{'='*60}")
        
        try:
            # 读取原始数据
            file_path = os.path.join(self.raw_dir, 'macro', 'hs300_index.csv')
            df = pd.read_csv(file_path)
            
            print(f"原始数据：{len(df)} 条记录")
            
            # 1. 删除重复数据
            before_dedup = len(df)
            # 检查列名是中文还是英文
            date_col = 'date' if 'date' in df.columns else '日期'
            df = df.drop_duplicates(subset=[date_col])
            after_dedup = len(df)
            if before_dedup != after_dedup:
                print(f"✅ 删除重复数据：{before_dedup - after_dedup} 条")
            
            # 2. 数据类型转换
            df[date_col] = pd.to_datetime(df[date_col])
            
            # 确保数值列为float类型（根据实际列名）
            if 'open' in df.columns:
                # 英文列名
                numeric_cols = ['open', 'close', 'high', 'low', 'volume']
            else:
                # 中文列名
                numeric_cols = ['开盘', '收盘', '最高', '最低', '成交量', '成交额']
            
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 3. 处理缺失值
            df[numeric_cols] = df[numeric_cols].fillna(method='ffill')
            
            # 4. 数据排序
            df = df.sort_values(date_col).reset_index(drop=True)
            
            # 保存清洗后的数据
            save_path = os.path.join(self.processed_dir, 'macro', 'hs300_index_cleaned.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 清洗完成：{len(df)} 条记录")
            print(f"   时间范围：{df[date_col].min()} 至 {df[date_col].max()}")
            print(f"   特征数量：{len(df.columns)} 个")
            
            return df
            
        except Exception as e:
            print(f"❌ 清洗失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def clean_all(self, stock_codes):
        """
        清洗所有股票的所有数据
        """
        print("\n" + "="*80)
        print("开始数据清洗")
        print("="*80)
        
        results = {}
        
        for symbol in stock_codes:
            print(f"\n\n{'#'*80}")
            print(f"处理股票：{symbol} ({self.stock_names[symbol]})")
            print(f"{'#'*80}")
            
            stock_results = {}
            
            # 清洗日线数据
            stock_results['daily_price'] = self.clean_daily_price(symbol)
            
            # 清洗财务数据
            stock_results['financial'] = self.clean_financial_data(symbol)
            
            # 清洗新闻数据
            stock_results['news'] = self.clean_news_data(symbol)
            
            results[symbol] = stock_results
        
        # 清洗行业数据
        print(f"\n\n{'#'*80}")
        print(f"处理行业和宏观数据")
        print(f"{'#'*80}")
        results['industry'] = self.clean_industry_data()
        results['macro'] = self.clean_macro_data()
        
        print("\n\n" + "="*80)
        print("✅ 数据清洗完成！")
        print("="*80)
        
        # 生成清洗报告
        self.generate_cleaning_report(results)
        
        return results
    
    def generate_cleaning_report(self, results):
        """生成数据清洗报告"""
        print("\n\n" + "="*80)
        print("数据清洗报告")
        print("="*80)
        
        for symbol in ['002555', '603444', '300418']:
            print(f"\n{symbol} ({self.stock_names[symbol]}):")
            print("-" * 80)
            
            for data_type, data in results[symbol].items():
                if data is not None:
                    print(f"  ✅ {data_type}: {len(data)} 条记录")
                else:
                    print(f"  ❌ {data_type}: 清洗失败")
        
        print(f"\n行业数据:")
        print("-" * 80)
        if results['industry'] is not None:
            print(f"  ✅ industry: {len(results['industry'])} 条记录")
        else:
            print(f"  ❌ industry: 清洗失败")
        
        print(f"\n宏观数据:")
        print("-" * 80)
        if results['macro'] is not None:
            print(f"  ✅ macro: {len(results['macro'])} 条记录")
        else:
            print(f"  ❌ macro: 清洗失败")
        
        print("\n" + "="*80)


def main():
    """主函数"""
    # 游戏行业三只股票
    stock_codes = ['002555', '603444', '300418']
    
    # 创建数据清洗器
    cleaner = DataCleaner()
    
    # 开始清洗数据
    cleaner.clean_all(stock_codes)


if __name__ == "__main__":
    main()

