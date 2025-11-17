import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 간단한 정규화 함수
def simple_scaler(data):
    """간단한 Min-Max 정규화"""
    min_val = np.min(data)
    max_val = np.max(data)
    return (data - min_val) / (max_val - min_val), min_val, max_val

def inverse_scaler(scaled_data, min_val, max_val):
    """정규화 역변환"""
    return scaled_data * (max_val - min_val) + min_val

# 간단한 MSE 계산 함수
def simple_mse(y_true, y_pred):
    """간단한 MSE 계산"""
    return np.mean((y_true - y_pred) ** 2)

class TimeSeriesForecaster:
    def __init__(self):
        self.data = None
        self.train_data = None
        self.test_data = None
        self.scaler_min = None
        self.scaler_max = None
        
    def generate_sample_data(self, start_date='2020-01-01', periods=365, trend=0.5, seasonal_amp=10, noise_level=2):
        """샘플 시계열 데이터 생성"""
        dates = pd.date_range(start=start_date, periods=periods, freq='D')
        
        # 트렌드 성분
        trend_component = trend * np.arange(periods)
        
        # 계절성 성분 (연간 주기)
        seasonal_component = seasonal_amp * np.sin(2 * np.pi * np.arange(periods) / 365.25)
        
        # 주간 성분
        weekly_component = 3 * np.sin(2 * np.pi * np.arange(periods) / 7)
        
        # 노이즈
        noise = np.random.normal(0, noise_level, periods)
        
        # 최종 데이터
        values = 100 + trend_component + seasonal_component + weekly_component + noise
        
        self.data = pd.DataFrame({
            'date': dates,
            'value': values
        }).set_index('date')
        
        return self.data
    
    def prepare_data(self, train_ratio=0.8, look_back=30):
        """데이터 전처리 및 학습/테스트 데이터 분할"""
        # 데이터 정규화
        scaled_data, self.scaler_min, self.scaler_max = simple_scaler(self.data.values)
        
        # 학습/테스트 데이터 분할
        train_size = int(len(scaled_data) * train_ratio)
        self.train_data = scaled_data[:train_size]
        self.test_data = scaled_data[train_size:]
        
        # 시퀀스 데이터 생성
        X_train, y_train = self.create_sequences(self.train_data, look_back)
        X_test, y_test = self.create_sequences(self.test_data, look_back)
        
        return X_train, y_train, X_test, y_test
    
    def create_sequences(self, data, look_back):
        """시퀀스 데이터 생성"""
        X, y = [], []
        for i in range(len(data) - look_back):
            X.append(data[i:(i + look_back), 0])
            y.append(data[i + look_back, 0])
        return np.array(X), np.array(y)
    
    def simple_forecast(self, look_back=30, forecast_days=30):
        """간단한 이동 평균 예측"""
        X_train, y_train, X_test, y_test = self.prepare_data(look_back=look_back)
        
        # 마지막 look_back일 데이터로 예측
        last_sequence = self.data['value'].values[-look_back:]
        forecasts = []
        
        for i in range(forecast_days):
            # 다음 날 예측 (단순 이동 평균)
            next_pred = np.mean(last_sequence[-7:])  # 최근 7일 평균
            forecasts.append(next_pred)
            last_sequence = np.append(last_sequence[1:], next_pred)
        
        # 예측 날짜 생성
        last_date = self.data.index[-1]
        forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days, freq='D')
        
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'forecast': forecasts
        }).set_index('date')
        
        return forecast_df
    
    def linear_regression_forecast(self, look_back=30, forecast_days=30):
        """선형 회귀 기반 예측"""
        from sklearn.linear_model import LinearRegression
        
        X_train, y_train, X_test, y_test = self.prepare_data(look_back=look_back)
        
        # 모델 학습
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # 예측
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        # 미래 예측
        last_sequence = self.test_data[-look_back:].flatten() if len(self.test_data) >= look_back else self.train_data[-look_back:].flatten()
        forecasts = []
        
        for i in range(forecast_days):
            next_pred = model.predict(last_sequence.reshape(1, -1))[0]
            forecasts.append(next_pred)
            last_sequence = np.append(last_sequence[1:], next_pred)
        
        # 역정규화
        forecasts_scaled = np.array(forecasts)
        forecasts_original = inverse_scaler(forecasts_scaled, self.scaler_min, self.scaler_max).flatten()
        
        # 예측 날짜 생성
        last_date = self.data.index[-1]
        forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days, freq='D')
        
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'forecast': forecasts_original
        }).set_index('date')
        
        # 성능 평가
        train_mse = simple_mse(y_train, train_pred)
        test_mse = simple_mse(y_test, test_pred)
        
        return forecast_df, train_mse, test_mse
    
    def plot_results(self, forecast_df, title='Time Series Forecast'):
        """결과 시각화"""
        plt.figure(figsize=(15, 8))
        
        # 과거 데이터
        plt.plot(self.data.index, self.data['value'], label='Historical Data', color='blue', alpha=0.7)
        
        # 예측 데이터
        plt.plot(forecast_df.index, forecast_df['forecast'], label='Forecast', color='red', linewidth=2, marker='o')
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
    def check_stationarity(self):
        """간단한 정상성 검정 (차분을 통한 확인)"""
        values = self.data['value'].values
        
        # 1차 차분
        diff_values = np.diff(values)
        
        # 차분 전후의 분산 비교
        original_var = np.var(values)
        diff_var = np.var(diff_values)
        
        print('원본 데이터 분산:', original_var)
        print('1차 차분 데이터 분산:', diff_var)
        print('분산 감소 비율:', (original_var - diff_var) / original_var * 100, '%')
        
        # 간단한 정상성 판단 (분산이 크게 감소하면 정상성이 있다고 가정)
        variance_reduction = (original_var - diff_var) / original_var
        
        if variance_reduction > 0.5:
            print("데이터는 정상성을 만족할 가능성이 높습니다 (분산 감소 > 50%)")
        else:
            print("데이터는 정상성을 만족하지 않을 가능성이 높습니다 (분산 감소 <= 50%)")
        
        return {
            'original_variance': original_var,
            'diff_variance': diff_var,
            'variance_reduction': variance_reduction
        }

def main():
    """메인 실행 함수"""
    print("=== 시계열 예측 프로그램 ===")
    print("샘플 데이터 생성 및 예측을 시작합니다...\n")
    
    # 예측기 초기화
    forecaster = TimeSeriesForecaster()
    
    # 샘플 데이터 생성
    print("1. 샘플 시계열 데이터 생성...")
    data = forecaster.generate_sample_data(
        start_date='2023-01-01', 
        periods=365, 
        trend=0.3, 
        seasonal_amp=15, 
        noise_level=3
    )
    print(f"데이터 생성 완료: {len(data)}일치 데이터")
    print(f"데이터 범위: {data.index.min()} ~ {data.index.max()}")
    print(f"값 범위: {data['value'].min():.2f} ~ {data['value'].max():.2f}\n")
    
    # 정상성 검정
    print("2. 정상성 검정...")
    forecaster.check_stationarity()
    print()
    
    # 간단한 예측
    print("3. 간단한 이동 평균 예측...")
    simple_forecast = forecaster.simple_forecast(look_back=30, forecast_days=30)
    print(f"예측 완료: {len(simple_forecast)}일치 예측")
    print(f"예측 기간: {simple_forecast.index.min()} ~ {simple_forecast.index.max()}")
    print(f"예측값 범위: {simple_forecast['forecast'].min():.2f} ~ {simple_forecast['forecast'].max():.2f}\n")
    
    # 선형 회귀 예측
    print("4. 선형 회귀 기반 예측...")
    lr_forecast, train_mse, test_mse = forecaster.linear_regression_forecast(look_back=30, forecast_days=30)
    print(f"선형 회귀 예측 완료: {len(lr_forecast)}일치 예측")
    print(f"훈련 MSE: {train_mse:.4f}")
    print(f"테스트 MSE: {test_mse:.4f}")
    print(f"예측값 범위: {lr_forecast['forecast'].min():.2f} ~ {lr_forecast['forecast'].max():.2f}\n")
    
    # 결과 시각화
    print("5. 결과 시각화...")
    forecaster.plot_results(simple_forecast, 'Simple Moving Average Forecast')
    forecaster.plot_results(lr_forecast, 'Linear Regression Forecast')
    
    # 예측 결과 출력
    print("\n=== 예측 결과 (선형 회귀) ===")
    print(lr_forecast.head(10))
    
    print("\n프로그램 실행 완료!")

if __name__ == "__main__":
    main()