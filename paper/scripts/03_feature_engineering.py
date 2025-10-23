# -*- coding: utf-8 -*-
"""
游戏行业股票特征工程 - 技术指标计算
目标：从清洗后的日线数据中提取技术指标特征
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# 尝试导入talib，如果没有则使用pandas实现
try:
    import talib
    HAS_TALIB = True
    print("✅ 使用TA-Lib库计算技术指标")
except ImportError:
    HAS_TALIB = False
    print("⚠️ 未安装TA-Lib，使用Pandas实现技术指标")

class TechnicalIndicatorCalculator:
    """技术指标计算器"""
    
    def __init__(self, processed_dir='data/processed', features_dir='data/features'):
        """
        初始化技术指标计算器
        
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
    
    def calculate_ma_indicators(self, df):
        """
        计算移动平均类指标
        
        指标：MA5, MA10, MA20, MA60, EMA12, EMA26
        """
        print("  📊 计算移动平均指标...")
        
        close = df['收盘'].values.astype(float)
        
        features = pd.DataFrame(index=df.index)
        
        # 简单移动平均
        if HAS_TALIB:
            features['MA5'] = talib.SMA(close, timeperiod=5)
            features['MA10'] = talib.SMA(close, timeperiod=10)
            features['MA20'] = talib.SMA(close, timeperiod=20)
            features['MA60'] = talib.SMA(close, timeperiod=60)
            features['EMA12'] = talib.EMA(close, timeperiod=12)
            features['EMA26'] = talib.EMA(close, timeperiod=26)
        else:
            features['MA5'] = df['收盘'].rolling(window=5).mean()
            features['MA10'] = df['收盘'].rolling(window=10).mean()
            features['MA20'] = df['收盘'].rolling(window=20).mean()
            features['MA60'] = df['收盘'].rolling(window=60).mean()
            features['EMA12'] = df['收盘'].ewm(span=12, adjust=False).mean()
            features['EMA26'] = df['收盘'].ewm(span=26, adjust=False).mean()
        
        # 价格与均线的偏离度
        features['price_ma5_ratio'] = df['收盘'] / features['MA5'] - 1
        features['price_ma20_ratio'] = df['收盘'] / features['MA20'] - 1
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_macd_indicators(self, df):
        """
        计算MACD指标
        
        指标：MACD_DIF, MACD_DEA, MACD_hist
        """
        print("  📊 计算MACD指标...")
        
        close = df['收盘'].values.astype(float)
        
        features = pd.DataFrame(index=df.index)
        
        if HAS_TALIB:
            macd, signal, hist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
            features['MACD_DIF'] = macd
            features['MACD_DEA'] = signal
            features['MACD_hist'] = hist
        else:
            # 手动计算MACD
            ema12 = df['收盘'].ewm(span=12, adjust=False).mean()
            ema26 = df['收盘'].ewm(span=26, adjust=False).mean()
            features['MACD_DIF'] = ema12 - ema26
            features['MACD_DEA'] = features['MACD_DIF'].ewm(span=9, adjust=False).mean()
            features['MACD_hist'] = features['MACD_DIF'] - features['MACD_DEA']
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_rsi_indicators(self, df):
        """
        计算RSI指标
        
        指标：RSI_6, RSI_12, RSI_24
        """
        print("  📊 计算RSI指标...")
        
        close = df['收盘'].values.astype(float)
        
        features = pd.DataFrame(index=df.index)
        
        if HAS_TALIB:
            features['RSI_6'] = talib.RSI(close, timeperiod=6)
            features['RSI_12'] = talib.RSI(close, timeperiod=12)
            features['RSI_24'] = talib.RSI(close, timeperiod=24)
        else:
            # 手动计算RSI
            for period in [6, 12, 24]:
                delta = df['收盘'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
                rs = gain / loss
                features[f'RSI_{period}'] = 100 - (100 / (1 + rs))
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_bollinger_bands(self, df):
        """
        计算布林带指标
        
        指标：BB_upper, BB_middle, BB_lower, BB_width, BB_position
        """
        print("  📊 计算布林带指标...")
        
        close = df['收盘'].values.astype(float)
        
        features = pd.DataFrame(index=df.index)
        
        if HAS_TALIB:
            upper, middle, lower = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2)
            features['BB_upper'] = upper
            features['BB_middle'] = middle
            features['BB_lower'] = lower
        else:
            # 手动计算布林带
            features['BB_middle'] = df['收盘'].rolling(window=20).mean()
            std = df['收盘'].rolling(window=20).std()
            features['BB_upper'] = features['BB_middle'] + 2 * std
            features['BB_lower'] = features['BB_middle'] - 2 * std
        
        # 布林带宽度（波动性指标）
        features['BB_width'] = (features['BB_upper'] - features['BB_lower']) / features['BB_middle']
        
        # 价格在布林带中的位置
        features['BB_position'] = (df['收盘'] - features['BB_lower']) / (features['BB_upper'] - features['BB_lower'])
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_kdj_indicators(self, df):
        """
        计算KDJ指标
        
        指标：KDJ_K, KDJ_D, KDJ_J
        """
        print("  📊 计算KDJ指标...")
        
        high = df['最高'].values.astype(float)
        low = df['最低'].values.astype(float)
        close = df['收盘'].values.astype(float)
        
        features = pd.DataFrame(index=df.index)
        
        if HAS_TALIB:
            k, d = talib.STOCH(high, low, close, 
                              fastk_period=9, 
                              slowk_period=3, 
                              slowd_period=3)
            features['KDJ_K'] = k
            features['KDJ_D'] = d
            features['KDJ_J'] = 3 * k - 2 * d
        else:
            # 手动计算KDJ
            n = 9
            low_list = pd.Series(low).rolling(window=n).min()
            high_list = pd.Series(high).rolling(window=n).max()
            
            rsv = (close - low_list) / (high_list - low_list) * 100
            features['KDJ_K'] = pd.Series(rsv).ewm(com=2).mean()
            features['KDJ_D'] = features['KDJ_K'].ewm(com=2).mean()
            features['KDJ_J'] = 3 * features['KDJ_K'] - 2 * features['KDJ_D']
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_volume_indicators(self, df):
        """
        计算成交量指标
        
        指标：VOL_MA5, VOL_MA20, volume_ratio, OBV, VWAP
        """
        print("  📊 计算成交量指标...")
        
        volume = df['成交量'].values.astype(float)
        close = df['收盘'].values.astype(float)
        
        features = pd.DataFrame(index=df.index)
        
        # 成交量移动平均
        if HAS_TALIB:
            features['VOL_MA5'] = talib.SMA(volume, timeperiod=5)
            features['VOL_MA20'] = talib.SMA(volume, timeperiod=20)
        else:
            features['VOL_MA5'] = df['成交量'].rolling(window=5).mean()
            features['VOL_MA20'] = df['成交量'].rolling(window=20).mean()
        
        # 量比
        features['volume_ratio'] = df['成交量'] / features['VOL_MA5']
        
        # OBV（能量潮）
        if HAS_TALIB:
            features['OBV'] = talib.OBV(close, volume)
        else:
            # 手动计算OBV
            obv = [0]
            for i in range(1, len(close)):
                if close[i] > close[i-1]:
                    obv.append(obv[-1] + volume[i])
                elif close[i] < close[i-1]:
                    obv.append(obv[-1] - volume[i])
                else:
                    obv.append(obv[-1])
            features['OBV'] = obv
        
        # VWAP（成交量加权平均价）
        if '成交额' in df.columns:
            features['VWAP'] = df['成交额'].rolling(window=20).sum() / df['成交量'].rolling(window=20).sum()
        
        # 换手率移动平均
        if '换手率' in df.columns:
            features['turnover_MA5'] = df['换手率'].rolling(window=5).mean()
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_volatility_indicators(self, df):
        """
        计算波动性指标
        
        指标：ATR, volatility_5d, volatility_20d, max_drawdown_20d
        """
        print("  📊 计算波动性指标...")
        
        high = df['最高'].values.astype(float)
        low = df['最低'].values.astype(float)
        close = df['收盘'].values.astype(float)
        
        features = pd.DataFrame(index=df.index)
        
        # ATR（真实波动幅度）
        if HAS_TALIB:
            features['ATR'] = talib.ATR(high, low, close, timeperiod=14)
        else:
            # 手动计算ATR
            high_low = df['最高'] - df['最低']
            high_close = np.abs(df['最高'] - df['收盘'].shift())
            low_close = np.abs(df['最低'] - df['收盘'].shift())
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = np.max(ranges, axis=1)
            features['ATR'] = pd.Series(true_range).rolling(window=14).mean()
        
        # 历史波动率
        returns = df['收盘'].pct_change()
        features['volatility_5d'] = returns.rolling(window=5).std() * np.sqrt(252)
        features['volatility_20d'] = returns.rolling(window=20).std() * np.sqrt(252)
        
        # 最大回撤
        cummax = df['收盘'].cummax()
        drawdown = (df['收盘'] - cummax) / cummax
        features['max_drawdown_20d'] = drawdown.rolling(window=20).min()
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_return_indicators(self, df):
        """
        计算收益率指标
        
        指标：return_1d, return_5d, return_10d, return_20d, return_60d
        """
        print("  📊 计算收益率指标...")
        
        features = pd.DataFrame(index=df.index)
        
        # 不同周期的收益率
        features['return_1d'] = df['收盘'].pct_change(1)
        features['return_5d'] = df['收盘'].pct_change(5)
        features['return_10d'] = df['收盘'].pct_change(10)
        features['return_20d'] = df['收盘'].pct_change(20)
        features['return_60d'] = df['收盘'].pct_change(60)
        
        # 对数收益率
        features['log_return_1d'] = np.log(df['收盘'] / df['收盘'].shift(1))
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_momentum_indicators(self, df):
        """
        计算动量指标
        
        指标：ROC, MOM, CCI
        """
        print("  📊 计算动量指标...")
        
        close = df['收盘'].values.astype(float)
        high = df['最高'].values.astype(float)
        low = df['最低'].values.astype(float)
        
        features = pd.DataFrame(index=df.index)
        
        # ROC（变动率指标）
        if HAS_TALIB:
            features['ROC_12'] = talib.ROC(close, timeperiod=12)
            features['ROC_25'] = talib.ROC(close, timeperiod=25)
        else:
            features['ROC_12'] = df['收盘'].pct_change(periods=12) * 100
            features['ROC_25'] = df['收盘'].pct_change(periods=25) * 100
        
        # MOM（动量指标）
        if HAS_TALIB:
            features['MOM_10'] = talib.MOM(close, timeperiod=10)
        else:
            features['MOM_10'] = df['收盘'] - df['收盘'].shift(10)
        
        # CCI（商品通道指数）
        if HAS_TALIB:
            features['CCI'] = talib.CCI(high, low, close, timeperiod=14)
        else:
            # 手动计算CCI
            tp = (df['最高'] + df['最低'] + df['收盘']) / 3
            ma = tp.rolling(window=14).mean()
            md = tp.rolling(window=14).apply(lambda x: np.abs(x - x.mean()).mean())
            features['CCI'] = (tp - ma) / (0.015 * md)
        
        print(f"     ✅ 计算完成：{len(features.columns)} 个指标")
        return features
    
    def calculate_all_technical_indicators(self, symbol):
        """
        计算所有技术指标
        
        Args:
            symbol: 股票代码
        """
        print(f"\n{'='*60}")
        print(f"计算 {symbol} ({self.stock_names[symbol]}) 的技术指标特征")
        print(f"{'='*60}")
        
        # 读取清洗后的数据
        input_path = os.path.join(self.processed_dir, f'stock_{symbol}', 'daily_price_cleaned.csv')
        
        if not os.path.exists(input_path):
            print(f"❌ 错误：找不到文件 {input_path}")
            return None
        
        df = pd.read_csv(input_path)
        df['日期'] = pd.to_datetime(df['日期'])
        
        print(f"📁 读取数据：{len(df)} 条记录")
        
        # 计算各类技术指标
        all_features = []
        
        # 1. 移动平均指标
        ma_features = self.calculate_ma_indicators(df)
        all_features.append(ma_features)
        
        # 2. MACD指标
        macd_features = self.calculate_macd_indicators(df)
        all_features.append(macd_features)
        
        # 3. RSI指标
        rsi_features = self.calculate_rsi_indicators(df)
        all_features.append(rsi_features)
        
        # 4. 布林带指标
        bb_features = self.calculate_bollinger_bands(df)
        all_features.append(bb_features)
        
        # 5. KDJ指标
        kdj_features = self.calculate_kdj_indicators(df)
        all_features.append(kdj_features)
        
        # 6. 成交量指标
        volume_features = self.calculate_volume_indicators(df)
        all_features.append(volume_features)
        
        # 7. 波动性指标
        volatility_features = self.calculate_volatility_indicators(df)
        all_features.append(volatility_features)
        
        # 8. 收益率指标
        return_features = self.calculate_return_indicators(df)
        all_features.append(return_features)
        
        # 9. 动量指标
        momentum_features = self.calculate_momentum_indicators(df)
        all_features.append(momentum_features)
        
        # 合并所有特征
        technical_features = pd.concat(all_features, axis=1)
        
        # 添加日期和基础信息
        final_df = pd.DataFrame()
        final_df['日期'] = df['日期']
        final_df['股票代码'] = symbol
        final_df['股票名称'] = self.stock_names[symbol]
        final_df['收盘'] = df['收盘']
        
        # 合并技术指标
        final_df = pd.concat([final_df, technical_features], axis=1)
        
        # 保存结果
        output_dir = os.path.join(self.features_dir, f'stock_{symbol}')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'technical_features.csv')
        
        final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        print(f"\n{'='*60}")
        print(f"✅ 技术指标计算完成！")
        print(f"   总特征数：{len(technical_features.columns)} 个")
        print(f"   保存路径：{output_path}")
        print(f"   数据行数：{len(final_df)} 行")
        print(f"{'='*60}")
        
        # 显示特征统计
        self.show_feature_statistics(technical_features)
        
        return final_df
    
    def show_feature_statistics(self, features):
        """显示特征统计信息"""
        print(f"\n📊 特征统计信息：")
        print(f"{'特征名称':<25} {'非空值数':<10} {'缺失率':<10} {'均值':<12} {'标准差':<12}")
        print("-" * 80)
        
        for col in features.columns[:10]:  # 只显示前10个特征
            non_null = features[col].notna().sum()
            missing_rate = (1 - non_null / len(features)) * 100
            mean_val = features[col].mean()
            std_val = features[col].std()
            
            print(f"{col:<25} {non_null:<10} {missing_rate:<10.2f}% {mean_val:<12.4f} {std_val:<12.4f}")
        
        if len(features.columns) > 10:
            print(f"... 还有 {len(features.columns) - 10} 个特征未显示")
    
    def process_all_stocks(self, stock_codes):
        """
        处理所有股票
        
        Args:
            stock_codes: 股票代码列表
        """
        print("\n" + "="*60)
        print("开始批量计算技术指标")
        print("="*60)
        
        results = {}
        
        for symbol in stock_codes:
            result = self.calculate_all_technical_indicators(symbol)
            results[symbol] = result
        
        print("\n" + "="*60)
        print("✅ 所有股票技术指标计算完成！")
        print("="*60)
        
        return results


def main():
    """主函数"""
    # 游戏行业三只股票
    stock_codes = ['002555', '603444', '300418']
    
    # 创建计算器
    calculator = TechnicalIndicatorCalculator()
    
    # 计算所有股票的技术指标
    results = calculator.process_all_stocks(stock_codes)
    
    print("\n✨ 程序执行完毕！")


if __name__ == "__main__":
    main()

