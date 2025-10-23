# -*- coding: utf-8 -*-
"""
游戏行业股票基本面特征工程 - 增强版
目标：从财务数据中提取更多基本面指标特征
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

class EnhancedFinancialFeatureCalculator:
    """增强版基本面特征计算器"""
    
    def __init__(self, processed_dir='data/processed', features_dir='data/features'):
        """
        初始化基本面特征计算器
        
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
    
    def load_financial_data(self, symbol):
        """
        加载并转换财务数据
        
        Args:
            symbol: 股票代码
            
        Returns:
            df: 转换后的财务数据DataFrame
        """
        print(f"  📊 加载 {symbol} 的财务数据...")
        
        # 读取原始财务数据
        file_path = os.path.join(self.processed_dir, f'stock_{symbol}', 'financial_cleaned.csv')
        df = pd.read_csv(file_path)
        
        print(f"    原始数据：{len(df)} 条记录")
        
        # 数据透视：将长格式转换为宽格式
        # 以报告期为行，指标为列
        pivot_df = df.pivot_table(
            index='报告期',
            columns='指标',
            values='数值',
            aggfunc='first'  # 如果有重复，取第一个
        ).reset_index()
        
        # 转换报告期为日期格式
        pivot_df['报告期'] = pd.to_datetime(pivot_df['报告期'], format='%Y%m%d')
        
        # 按报告期排序
        pivot_df = pivot_df.sort_values('报告期').reset_index(drop=True)
        
        print(f"    转换后：{len(pivot_df)} 个报告期，{len(pivot_df.columns)-1} 个指标")
        
        return pivot_df
    
    def calculate_profitability_indicators(self, df):
        """
        计算盈利能力指标
        
        指标：ROE, ROA, 净利率, 毛利率, 营业利润率, 总资产报酬率, 成本费用利润率
        """
        print("  📊 计算盈利能力指标...")
        
        features = pd.DataFrame(index=df.index)
        
        # 1. ROE（净资产收益率）
        if '净资产收益率(ROE)' in df.columns:
            features['ROE'] = df['净资产收益率(ROE)']
        elif '净资产收益率' in df.columns:
            features['ROE'] = df['净资产收益率']
        
        # 2. ROA（总资产收益率）
        if '总资产报酬率(ROA)' in df.columns:
            features['ROA'] = df['总资产报酬率(ROA)']
        elif '总资产报酬率' in df.columns:
            features['ROA'] = df['总资产报酬率']
        elif '总资产净利率_平均' in df.columns:
            features['ROA'] = df['总资产净利率_平均']
        
        # 3. 净利率
        if '净利润' in df.columns and '营业收入' in df.columns:
            features['net_profit_margin'] = df['净利润'] / df['营业收入'] * 100
        
        # 4. 毛利率
        if '毛利润' in df.columns and '营业收入' in df.columns:
            features['gross_margin'] = df['毛利润'] / df['营业收入'] * 100
        elif '营业总收入' in df.columns and '营业成本' in df.columns:
            features['gross_margin'] = (df['营业总收入'] - df['营业成本']) / df['营业总收入'] * 100
        
        # 5. 营业利润率
        if '营业利润' in df.columns and '营业收入' in df.columns:
            features['operating_margin'] = df['营业利润'] / df['营业收入'] * 100
        
        # 6. 总资产报酬率
        if '总资产报酬率' in df.columns:
            features['total_asset_return'] = df['总资产报酬率']
        
        # 7. 成本费用利润率
        if '成本费用利润率' in df.columns:
            features['cost_profit_margin'] = df['成本费用利润率']
        
        # 8. 息税前利润率
        if '息税前利润率' in df.columns:
            features['ebit_margin'] = df['息税前利润率']
        
        # 9. 投入资本回报率
        if '投入资本回报率' in df.columns:
            features['roic'] = df['投入资本回报率']
        
        # 10. 总资本回报率
        if '总资本回报率' in df.columns:
            features['roce'] = df['总资本回报率']
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_liquidity_indicators(self, df):
        """
        计算偿债能力指标
        
        指标：流动比率, 速动比率, 现金比率, 资产负债率, 权益乘数, 利息保障倍数
        """
        print("  📊 计算偿债能力指标...")
        
        features = pd.DataFrame(index=df.index)
        
        # 1. 流动比率
        if '流动资产' in df.columns and '流动负债' in df.columns:
            features['current_ratio'] = df['流动资产'] / df['流动负债']
        
        # 2. 速动比率
        if '速动比率' in df.columns:
            features['quick_ratio'] = df['速动比率']
        elif '保守速动比率' in df.columns:
            features['quick_ratio'] = df['保守速动比率']
        
        # 3. 现金比率
        if '货币资金' in df.columns and '流动负债' in df.columns:
            features['cash_ratio'] = df['货币资金'] / df['流动负债']
        
        # 4. 资产负债率
        if '总负债' in df.columns and '总资产' in df.columns:
            features['debt_to_asset_ratio'] = df['总负债'] / df['总资产'] * 100
        
        # 5. 权益乘数
        if '总资产' in df.columns and '净资产' in df.columns:
            features['equity_multiplier'] = df['总资产'] / df['净资产']
        
        # 6. 利息保障倍数
        if '净利润' in df.columns and '财务费用' in df.columns:
            # 利息保障倍数 = (净利润 + 财务费用) / 财务费用
            features['interest_coverage'] = (df['净利润'] + df['财务费用']) / df['财务费用']
        
        # 7. 产权比率
        if '产权比率' in df.columns:
            features['equity_ratio'] = df['产权比率']
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_operating_indicators(self, df):
        """
        计算运营能力指标
        
        指标：应收账款周转率, 存货周转率, 总资产周转率, 固定资产周转率
        """
        print("  📊 计算运营能力指标...")
        
        features = pd.DataFrame(index=df.index)
        
        # 1. 应收账款周转率
        if '应收账款周转率' in df.columns:
            features['receivable_turnover'] = df['应收账款周转率']
        elif '营业收入' in df.columns and '应收账款' in df.columns:
            features['receivable_turnover'] = df['营业收入'] / df['应收账款']
        
        # 2. 应收账款周转天数
        if '应收账款周转天数' in df.columns:
            features['receivable_days'] = df['应收账款周转天数']
        elif 'receivable_turnover' in features.columns:
            features['receivable_days'] = 365 / features['receivable_turnover']
        
        # 3. 存货周转率
        if '存货周转率' in df.columns:
            features['inventory_turnover'] = df['存货周转率']
        elif '营业成本' in df.columns and '存货' in df.columns:
            features['inventory_turnover'] = df['营业成本'] / df['存货']
        
        # 4. 存货周转天数
        if '存货周转天数' in df.columns:
            features['inventory_days'] = df['存货周转天数']
        elif 'inventory_turnover' in features.columns:
            features['inventory_days'] = 365 / features['inventory_turnover']
        
        # 5. 总资产周转率
        if '总资产周转率' in df.columns:
            features['total_asset_turnover'] = df['总资产周转率']
        elif '营业收入' in df.columns and '总资产' in df.columns:
            features['total_asset_turnover'] = df['营业收入'] / df['总资产']
        
        # 6. 总资产周转天数
        if '总资产周转天数' in df.columns:
            features['total_asset_days'] = df['总资产周转天数']
        elif 'total_asset_turnover' in features.columns:
            features['total_asset_days'] = 365 / features['total_asset_turnover']
        
        # 7. 固定资产周转率
        if '营业收入' in df.columns and '固定资产' in df.columns:
            features['fixed_asset_turnover'] = df['营业收入'] / df['固定资产']
        
        # 8. 应付账款周转率
        if '应付账款周转率' in df.columns:
            features['payable_turnover'] = df['应付账款周转率']
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_growth_indicators(self, df):
        """
        计算成长能力指标
        
        指标：营收增长率, 净利润增长率, 总资产增长率, 净资产增长率
        """
        print("  📊 计算成长能力指标...")
        
        features = pd.DataFrame(index=df.index)
        
        # 1. 营收增长率（同比）
        if '营业收入' in df.columns:
            features['revenue_growth_yoy'] = df['营业收入'].pct_change(4) * 100  # 4个季度前
        
        # 2. 净利润增长率（同比）
        if '净利润' in df.columns:
            features['profit_growth_yoy'] = df['净利润'].pct_change(4) * 100
        
        # 3. 归母净利润增长率
        if '归属母公司净利润增长率' in df.columns:
            features['parent_profit_growth'] = df['归属母公司净利润增长率']
        elif '归母净利润' in df.columns:
            features['parent_profit_growth'] = df['归母净利润'].pct_change(4) * 100
        
        # 4. 总资产增长率（同比）
        if '总资产' in df.columns:
            features['asset_growth_yoy'] = df['总资产'].pct_change(4) * 100
        
        # 5. 净资产增长率（同比）
        if '净资产' in df.columns:
            features['equity_growth_yoy'] = df['净资产'].pct_change(4) * 100
        
        # 6. 营收增长率（环比）
        if '营业收入' in df.columns:
            features['revenue_growth_qoq'] = df['营业收入'].pct_change(1) * 100
        
        # 7. 净利润增长率（环比）
        if '净利润' in df.columns:
            features['profit_growth_qoq'] = df['净利润'].pct_change(1) * 100
        
        # 8. 扣非净利润增长率
        if '扣非净利润' in df.columns:
            features['non_gaap_profit_growth'] = df['扣非净利润'].pct_change(4) * 100
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_valuation_indicators(self, df):
        """
        计算估值指标
        
        指标：PE, PB, PS, PEG, 市净率, 市销率, 每股收益
        """
        print("  📊 计算估值指标...")
        
        features = pd.DataFrame(index=df.index)
        
        # 1. 基本每股收益
        if '基本每股收益' in df.columns:
            features['eps'] = df['基本每股收益']
        
        # 2. 摊薄每股收益
        if '摊薄每股收益' in df.columns:
            features['diluted_eps'] = df['摊薄每股收益']
        
        # 3. 每股净资产
        if '每股净资产' in df.columns:
            features['bps'] = df['每股净资产']
        
        # 4. 每股营业收入
        if '每股营业收入' in df.columns:
            features['sps'] = df['每股营业收入']
        
        # 5. 每股现金流
        if '每股现金流' in df.columns:
            features['cps'] = df['每股现金流']
        
        # 6. 市盈率
        if '市盈率' in df.columns:
            features['PE'] = df['市盈率']
        
        # 7. 市净率
        if '市净率' in df.columns:
            features['PB'] = df['市净率']
        
        # 8. 市销率
        if '市销率' in df.columns:
            features['PS'] = df['市销率']
        
        # 9. PEG（市盈率相对盈利增长比率）
        if 'PE' in features.columns and 'profit_growth_yoy' in df.columns:
            features['PEG'] = features['PE'] / df['profit_growth_yoy']
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_risk_indicators(self, df):
        """
        计算风险指标
        
        指标：产权比率, 财务杠杆, 经营杠杆, 综合杠杆, 商誉占比
        """
        print("  📊 计算风险指标...")
        
        features = pd.DataFrame(index=df.index)
        
        # 1. 产权比率
        if '产权比率' in df.columns:
            features['equity_ratio'] = df['产权比率']
        
        # 2. 财务杠杆
        if '总负债' in df.columns and '净资产' in df.columns:
            features['financial_leverage'] = df['总负债'] / df['净资产']
        
        # 3. 经营杠杆（营业利润变动率 / 营业收入变动率）
        if '营业利润' in df.columns and '营业收入' in df.columns:
            profit_change = df['营业利润'].pct_change()
            revenue_change = df['营业收入'].pct_change()
            features['operating_leverage'] = profit_change / revenue_change
        
        # 4. 商誉占比
        if '商誉' in df.columns and '总资产' in df.columns:
            features['goodwill_ratio'] = df['商誉'] / df['总资产'] * 100
        
        # 5. 成本费用率
        if '成本费用率' in df.columns:
            features['cost_rate'] = df['成本费用率']
        
        # 6. 所得税率
        if '所得税/利润总额' in df.columns:
            features['tax_rate'] = df['所得税/利润总额']
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_quality_indicators(self, df):
        """
        计算质量指标
        
        指标：扣非ROE, 扣非净利润占比, 经营性现金流质量
        """
        print("  📊 计算质量指标...")
        
        features = pd.DataFrame(index=df.index)
        
        # 1. 扣非ROE
        if '净资产收益率_平均_扣除非经常损益' in df.columns:
            features['roe_excl_non_recurring'] = df['净资产收益率_平均_扣除非经常损益']
        
        # 2. 扣非净利润占比
        if '扣非净利润' in df.columns and '净利润' in df.columns:
            features['non_gaap_profit_ratio'] = df['扣非净利润'] / df['净利润'] * 100
        
        # 3. 经营性现金流质量
        if '经营活动现金流净额' in df.columns and '净利润' in df.columns:
            features['cash_flow_quality'] = df['经营活动现金流净额'] / df['净利润']
        
        # 4. 息前税后总资产报酬率
        if '息前税后总资产报酬率_平均' in df.columns:
            features['ebit_after_tax_roa'] = df['息前税后总资产报酬率_平均']
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_all_financial_features(self, symbol):
        """
        计算所有基本面特征
        
        Args:
            symbol: 股票代码
        """
        print(f"\n{'='*60}")
        print(f"计算 {symbol} ({self.stock_names[symbol]}) 的增强基本面特征")
        print(f"{'='*60}")
        
        # 加载财务数据
        df = self.load_financial_data(symbol)
        
        if df is None or len(df) == 0:
            print(f"❌ 错误：无法加载 {symbol} 的财务数据")
            return None
        
        # 计算各类基本面指标
        all_features = []
        
        # 1. 盈利能力指标
        profitability_features = self.calculate_profitability_indicators(df)
        all_features.append(profitability_features)
        
        # 2. 偿债能力指标
        liquidity_features = self.calculate_liquidity_indicators(df)
        all_features.append(liquidity_features)
        
        # 3. 运营能力指标
        operating_features = self.calculate_operating_indicators(df)
        all_features.append(operating_features)
        
        # 4. 成长能力指标
        growth_features = self.calculate_growth_indicators(df)
        all_features.append(growth_features)
        
        # 5. 估值指标
        valuation_features = self.calculate_valuation_indicators(df)
        all_features.append(valuation_features)
        
        # 6. 风险指标
        risk_features = self.calculate_risk_indicators(df)
        all_features.append(risk_features)
        
        # 7. 质量指标
        quality_features = self.calculate_quality_indicators(df)
        all_features.append(quality_features)
        
        # 合并所有特征
        financial_features = pd.concat(all_features, axis=1)
        
        # 添加基础信息
        final_df = pd.DataFrame()
        final_df['报告期'] = df['报告期']
        final_df['股票代码'] = symbol
        final_df['股票名称'] = self.stock_names[symbol]
        
        # 合并基本面指标
        final_df = pd.concat([final_df, financial_features], axis=1)
        
        # 保存结果
        output_dir = os.path.join(self.features_dir, f'stock_{symbol}')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'financial_features_enhanced.csv')
        
        final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        print(f"\n{'='*60}")
        print(f"✅ 增强基本面特征计算完成！")
        print(f"   总特征数：{len(financial_features.columns)} 个")
        print(f"   保存路径：{output_path}")
        print(f"   数据行数：{len(final_df)} 行")
        print(f"{'='*60}")
        
        # 显示特征统计
        print(f"\n📊 特征统计：总特征数 {len(financial_features.columns)} 个，数据行数 {len(financial_features)} 行")
        
        return final_df
    
    def show_feature_statistics(self, features):
        """显示特征统计信息"""
        print(f"\n📊 特征统计信息：")
        print(f"总特征数：{len(features.columns)} 个")
        print(f"数据行数：{len(features)} 行")
        
        # 显示前10个特征的基本信息
        print(f"\n前10个特征：")
        for i, col in enumerate(features.columns[:10]):
            non_null = int(features[col].notna().sum())
            missing_rate = (1 - non_null / len(features)) * 100
            print(f"  {i+1:2d}. {col} - 非空值: {non_null}, 缺失率: {missing_rate:.1f}%")
        
        if len(features.columns) > 10:
            print(f"... 还有 {len(features.columns) - 10} 个特征未显示")
    
    def process_all_stocks(self, stock_codes):
        """
        处理所有股票
        
        Args:
            stock_codes: 股票代码列表
        """
        print("\n" + "="*60)
        print("开始批量计算增强基本面特征")
        print("="*60)
        
        results = {}
        
        for symbol in stock_codes:
            result = self.calculate_all_financial_features(symbol)
            results[symbol] = result
        
        print("\n" + "="*60)
        print("✅ 所有股票增强基本面特征计算完成！")
        print("="*60)
        
        return results


def main():
    """主函数"""
    # 游戏行业三只股票
    stock_codes = ['002555', '603444', '300418']
    
    # 创建计算器
    calculator = EnhancedFinancialFeatureCalculator()
    
    # 计算所有股票的增强基本面特征
    results = calculator.process_all_stocks(stock_codes)
    
    print("\n✨ 程序执行完毕！")


if __name__ == "__main__":
    main()
