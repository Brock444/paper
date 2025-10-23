# -*- coding: utf-8 -*-
"""
游戏行业股票数据采集脚本
目标：采集3只股票的完整数据用于多模态深度学习模型训练
"""

import akshare as ak
import pandas as pd
import os
from datetime import datetime, timedelta
import time
import warnings
warnings.filterwarnings('ignore')

class GameStockDataCollector:
    """游戏行业股票数据采集器"""
    
    def __init__(self, stock_codes, data_dir='data/raw'):
        """
        初始化数据采集器
        
        Args:
            stock_codes: 股票代码列表
            data_dir: 数据保存目录
        """
        self.stock_codes = stock_codes
        self.data_dir = data_dir
        self.stock_names = {
            '002555': '三七互娱',
            '603444': '吉比特',
            '300418': '昆仑万维'
        }
        
        # 创建数据目录
        os.makedirs(data_dir, exist_ok=True)
        
    def collect_daily_price(self, symbol, start_date='20200101'):
        """
        采集日线数据（K线数据）
        
        包含特征：
        - 开盘价、收盘价、最高价、最低价
        - 成交量、成交额
        - 涨跌幅、换手率
        - 振幅
        """
        print(f"\n{'='*60}")
        print(f"正在采集 {symbol} ({self.stock_names[symbol]}) 的日线数据...")
        print(f"{'='*60}")
        
        try:
            # 获取历史数据（前复权）
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=datetime.now().strftime("%Y%m%d"),
                adjust="qfq"  # 前复权
            )
            
            if df is None or len(df) == 0:
                print(f"❌ 未获取到数据")
                return None
            
            # 数据清洗
            df = df.drop_duplicates(subset=['日期'])
            df = df.sort_values('日期').reset_index(drop=True)
            
            # 保存数据
            save_path = os.path.join(self.data_dir, f'stock_{symbol}', 'daily_price.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 采集完成：{len(df)} 条记录")
            print(f"   时间范围：{df['日期'].min()} 至 {df['日期'].max()}")
            print(f"   特征数量：{len(df.columns)} 个")
            print(f"   特征列表：{list(df.columns)}")
            
            return df
            
        except Exception as e:
            print(f"❌ 采集失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def collect_financial_data(self, symbol):
        """
        采集财务数据（季度财报）
        
        包含特征：
        - 盈利能力：营收、净利润、ROE、ROA、净利率、毛利率
        - 偿债能力：资产负债率、流动比率、速动比率
        - 运营能力：应收账款周转率、存货周转率、总资产周转率
        - 成长能力：营收增长率、净利润增长率
        - 估值指标：PE、PB、PS
        """
        print(f"\n{'='*60}")
        print(f"正在采集 {symbol} ({self.stock_names[symbol]}) 的财务数据...")
        print(f"{'='*60}")
        
        try:
            # 获取财务指标
            df = ak.stock_financial_abstract(symbol=symbol)
            
            if df is None or len(df) == 0:
                print(f"❌ 未获取到数据")
                return None
            
            # 数据清洗
            df = df.drop_duplicates()
            
            # 保存数据
            save_path = os.path.join(self.data_dir, f'stock_{symbol}', 'financial.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 采集完成：{len(df)} 条记录")
            print(f"   特征数量：{len(df.columns)} 个")
            print(f"   特征列表：{list(df.columns)}")
            
            return df
            
        except Exception as e:
            print(f"❌ 采集失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def collect_news_data(self, symbol, limit=2000):
        """
        采集新闻数据
        
        包含特征：
        - 新闻标题、内容
        - 新闻时间
        - 新闻来源
        """
        print(f"\n{'='*60}")
        print(f"正在采集 {symbol} ({self.stock_names[symbol]}) 的新闻数据...")
        print(f"{'='*60}")
        
        try:
            # 获取新闻
            df = ak.stock_news_em(symbol=symbol)
            
            if df is None or len(df) == 0:
                print(f"❌ 未获取到数据")
                return None
            
            # 限制数量
            if len(df) > limit:
                df = df.head(limit)
            
            # 数据清洗
            df = df.drop_duplicates(subset=['新闻标题'])
            
            # 尝试按时间排序（如果列存在）
            time_cols = [col for col in df.columns if '时间' in col or 'time' in col.lower()]
            if time_cols:
                df = df.sort_values(time_cols[0]).reset_index(drop=True)
            else:
                df = df.reset_index(drop=True)
            
            # 保存数据
            save_path = os.path.join(self.data_dir, f'stock_{symbol}', 'news.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 采集完成：{len(df)} 条新闻")
            if time_cols:
                print(f"   时间范围：{df[time_cols[0]].min()} 至 {df[time_cols[0]].max()}")
            print(f"   特征数量：{len(df.columns)} 个")
            print(f"   特征列表：{list(df.columns)}")
            
            return df
            
        except Exception as e:
            print(f"❌ 采集失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def collect_capital_flow(self, symbol):
        """
        采集资金流向数据
        
        包含特征：
        - 主力资金流入/流出
        - 超大单、大单、中单、小单
        - 北向资金
        """
        print(f"\n{'='*60}")
        print(f"正在采集 {symbol} ({self.stock_names[symbol]}) 的资金流向数据...")
        print(f"{'='*60}")
        
        try:
            # 获取资金流向（最近100天）
            df = ak.stock_fund_flow_individual(symbol=symbol)
            
            if df is None or len(df) == 0:
                print(f"❌ 未获取到数据")
                return None
            
            # 数据清洗
            df = df.drop_duplicates()
            
            # 保存数据
            save_path = os.path.join(self.data_dir, f'stock_{symbol}', 'capital_flow.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 采集完成：{len(df)} 条记录")
            print(f"   特征数量：{len(df.columns)} 个")
            print(f"   特征列表：{list(df.columns)}")
            
            return df
            
        except Exception as e:
            print(f"❌ 采集失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def collect_announcements(self, symbol):
        """
        采集公告数据
        
        包含特征：
        - 公告标题、内容
        - 公告时间
        - 公告类型
        """
        print(f"\n{'='*60}")
        print(f"正在采集 {symbol} ({self.stock_names[symbol]}) 的公告数据...")
        print(f"{'='*60}")
        
        try:
            # 获取公告 - 使用正确的股票代码格式
            # 需要将股票代码转换为akshare需要的格式
            stock_code_map = {
                '002555': 'sz002555',
                '603444': 'sh603444',
                '300418': 'sz300418'
            }
            
            code = stock_code_map.get(symbol, symbol)
            df = ak.stock_notice_report(symbol=code)
            
            if df is None or len(df) == 0:
                print(f"❌ 未获取到数据")
                return None
            
            # 数据清洗
            title_cols = [col for col in df.columns if '标题' in col or 'title' in col.lower()]
            if title_cols:
                df = df.drop_duplicates(subset=[title_cols[0]])
            
            # 保存数据
            save_path = os.path.join(self.data_dir, f'stock_{symbol}', 'announcements.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 采集完成：{len(df)} 条公告")
            print(f"   特征数量：{len(df.columns)} 个")
            print(f"   特征列表：{list(df.columns)}")
            
            return df
            
        except Exception as e:
            print(f"❌ 采集失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def collect_industry_data(self):
        """
        采集行业数据（游戏行业整体数据）
        
        包含特征：
        - 行业平均PE、PB
        - 行业指数走势
        - 行业景气度
        """
        print(f"\n{'='*60}")
        print(f"正在采集游戏行业数据...")
        print(f"{'='*60}")
        
        try:
            # 获取所有行业板块数据
            df = ak.stock_board_industry_name_em()
            
            if df is None or len(df) == 0:
                print(f"❌ 未获取到数据")
                return None
            
            # 筛选游戏行业
            if '板块名称' in df.columns:
                game_df = df[df['板块名称'].str.contains('游戏', na=False)]
            else:
                game_df = df
            
            # 保存数据
            save_path = os.path.join(self.data_dir, 'industry', 'game_industry.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            game_df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 采集完成：{len(game_df)} 条记录")
            print(f"   特征数量：{len(game_df.columns)} 个")
            
            return game_df
            
        except Exception as e:
            print(f"❌ 采集失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def collect_macro_data(self):
        """
        采集宏观经济数据
        
        包含特征：
        - GDP增长率
        - CPI、PPI
        - M2增长率
        - 利率水平
        - 沪深300指数
        """
        print(f"\n{'='*60}")
        print(f"正在采集宏观经济数据...")
        print(f"{'='*60}")
        
        try:
            # 获取沪深300指数
            df = ak.stock_zh_index_daily(symbol="sh000300")
            
            if df is None or len(df) == 0:
                print(f"❌ 未获取到数据")
                return None
            
            # 保存数据
            save_path = os.path.join(self.data_dir, 'macro', 'hs300_index.csv')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            
            print(f"✅ 采集完成：{len(df)} 条记录")
            print(f"   特征数量：{len(df.columns)} 个")
            
            return df
            
        except Exception as e:
            print(f"❌ 采集失败：{e}")
            import traceback
            traceback.print_exc()
            return None
    
    def collect_all_stocks(self):
        """采集所有股票的所有数据"""
        print("\n" + "="*80)
        print("开始采集游戏行业股票数据")
        print("目标股票：三七互娱(002555)、吉比特(603444)、昆仑万维(300418)")
        print("="*80)
        
        results = {}
        
        for symbol in self.stock_codes:
            print(f"\n\n{'#'*80}")
            print(f"处理股票：{symbol} ({self.stock_names[symbol]})")
            print(f"{'#'*80}")
            
            stock_results = {}
            
            # 采集日线数据
            stock_results['daily_price'] = self.collect_daily_price(symbol)
            time.sleep(2)
            
            # 采集财务数据
            stock_results['financial'] = self.collect_financial_data(symbol)
            time.sleep(2)
            
            # 采集新闻数据
            stock_results['news'] = self.collect_news_data(symbol)
            time.sleep(2)
            
            # 采集资金流向数据
            stock_results['capital_flow'] = self.collect_capital_flow(symbol)
            time.sleep(2)
            
            # 采集公告数据
            stock_results['announcements'] = self.collect_announcements(symbol)
            time.sleep(2)
            
            results[symbol] = stock_results
        
        # 采集行业数据
        print(f"\n\n{'#'*80}")
        print(f"采集行业和宏观数据")
        print(f"{'#'*80}")
        results['industry'] = self.collect_industry_data()
        time.sleep(2)
        
        results['macro'] = self.collect_macro_data()
        
        print("\n\n" + "="*80)
        print("✅ 数据采集完成！")
        print("="*80)
        
        # 生成数据采集报告
        self.generate_collection_report(results)
        
        return results
    
    def generate_collection_report(self, results):
        """生成数据采集报告"""
        print("\n\n" + "="*80)
        print("数据采集报告")
        print("="*80)
        
        for symbol in self.stock_codes:
            print(f"\n{symbol} ({self.stock_names[symbol]}):")
            print("-" * 80)
            
            for data_type, data in results[symbol].items():
                if data is not None:
                    print(f"  ✅ {data_type}: {len(data)} 条记录")
                else:
                    print(f"  ❌ {data_type}: 采集失败")
        
        print(f"\n行业数据:")
        print("-" * 80)
        if results['industry'] is not None:
            print(f"  ✅ industry: {len(results['industry'])} 条记录")
        else:
            print(f"  ❌ industry: 采集失败")
        
        print(f"\n宏观数据:")
        print("-" * 80)
        if results['macro'] is not None:
            print(f"  ✅ macro: {len(results['macro'])} 条记录")
        else:
            print(f"  ❌ macro: 采集失败")
        
        print("\n" + "="*80)


def main():
    """主函数"""
    # 游戏行业三只股票
    stock_codes = ['002555', '603444', '300418']
    
    # 创建数据采集器
    collector = GameStockDataCollector(stock_codes)
    
    # 开始采集数据
    collector.collect_all_stocks()


if __name__ == "__main__":
    main()

