import numpy as np
import math
import sys
import matplotlib
# 设置matplotlib后端，适用于WSL环境
try:
    import matplotlib.pyplot as plt
    # 尝试使用默认后端
except ImportError:
    # 如果默认后端不可用，使用Agg后端（无GUI）
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    print("注意: 使用Agg后端，图形将只能保存为文件，无法直接显示")

# 解决中文字体显示问题
import matplotlib.font_manager as fm
from matplotlib import rcParams

# 设置中文字体，解决WSL环境下中文显示问题
try:
    # 尝试使用系统中文字体
    font_list = ['DejaVu Sans', 'Liberation Sans', 'Arial', 'sans-serif']
    for font in font_list:
        if font in [f.name for f in fm.fontManager.ttflist]:
            rcParams['font.sans-serif'] = [font]
            break
    else:
        # 如果没有找到合适字体，使用默认字体并禁用中文字体警告
        rcParams['font.sans-serif'] = ['DejaVu Sans']
    
    rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    # 设置字体大小
    rcParams['font.size'] = 10
    rcParams['axes.titlesize'] = 12
    rcParams['axes.labelsize'] = 10
    rcParams['xtick.labelsize'] = 9
    rcParams['ytick.labelsize'] = 9
    rcParams['legend.fontsize'] = 9
    
    print(f"已设置字体: {rcParams['font.sans-serif'][0]}")
except Exception as e:
    print(f"字体设置警告: {e}，将使用默认字体")
    rcParams['font.sans-serif'] = ['DejaVu Sans']
    rcParams['axes.unicode_minus'] = False

from matplotlib.animation import FuncAnimation
from typing import Dict, List, Tuple
import pandas as pd
import time
import os

# -----------------------------------------------------------------------------
# 模型外生变量 (Exogenous Variables) - 模型的参数和初始条件
# 这些变量构成了模型的“游戏规则”和“初始状态”，在模拟过程中保持不变。
# -----------------------------------------------------------------------------

# 基本结构参数 (Structural Parameters)
Nl = [4, 4]  # 每个国家的行业数量 (对应 tex 中的 N_l)
Ml = [2, 2]  # 每个国家的纯本土化部门数量 (对应 tex 中的 M_l)
M = 2        # 生产要素数量 (如劳动力、资本，对应 tex 中的 M)

# 初始出口配额 (Initial Export Quotas)
# 对应 tex 中 Export_t 的初始值，是模型开始时的外部需求设定
INITIAL_EXPORT = [
    [1.0, 0.8, 1.2, 1.0],
    [0.8, 1.0, 0.9, 1.2]
]

# 生产率参数 A (Productivity Parameter A)
# 对应 tex 公式(1) 中的 A_i
A_PARAMS = [
    [1.5, 1.4, 1.6, 1.5],
    [1.4, 1.6, 1.3, 1.5]
]

# 技术系数矩阵 alpha (Technology Coefficient Matrix alpha)
# 对应 tex 公式(1) 中的 alpha_ij, 代表投入产出弹性
ALPHA_PARAMS = [
    [
        [0.15, 0.12, 0.10, 0.08, 0.25, 0.30], 
        [0.12, 0.15, 0.12, 0.08, 0.26, 0.27], 
        [0.10, 0.12, 0.18, 0.10, 0.24, 0.26], 
        [0.12, 0.08, 0.12, 0.15, 0.25, 0.28]  
    ],
    [
        [0.16, 0.12, 0.12, 0.08, 0.26, 0.26],  
        [0.12, 0.16, 0.12, 0.10, 0.25, 0.25],  
        [0.12, 0.08, 0.15, 0.15, 0.25, 0.25],  
        [0.12, 0.15, 0.12, 0.16, 0.23, 0.22]   
    ]
]

# 生产中的国内外产品替代参数 gamma (Substitution Parameter gamma in Production)
# 对应 tex 公式(1) 中的 gamma_ij
GAMMA_PARAMS = [
    [
        [0.6, 0.5, 0.4, 0.5],
        [0.5, 0.6, 0.5, 0.4],
        [0.4, 0.5, 0.6, 0.5],
        [0.5, 0.4, 0.5, 0.6]
    ],
    [
        [0.55, 0.45, 0.5, 0.55],
        [0.45, 0.55, 0.45, 0.5], 
        [0.5, 0.45, 0.55, 0.45],
        [0.55, 0.5, 0.45, 0.55]
    ]
]

# 生产中的国内外产品替代弹性 rho (Substitution Elasticity rho in Production)
# 对应 tex 公式(1) 中的 rho_ij
RHO_PARAMS = [
    [
        [-0.2, -0.3, -0.25, -0.35],
        [-0.3, -0.2, -0.35, -0.25],
        [-0.25, -0.35, -0.2, -0.3],
        [-0.35, -0.25, -0.3, -0.2]
    ],
    [
        [-0.22, -0.32, -0.27, -0.33],
        [-0.32, -0.22, -0.33, -0.27],
        [-0.27, -0.33, -0.22, -0.32], 
        [-0.33, -0.27, -0.32, -0.22]
    ]
]

# 消费偏好参数 beta (Consumption Preference Parameter beta)
# 对应 tex 公式(3) 中的 beta_j
BETA_PARAMS = [
    [0.25, 0.25, 0.25, 0.25],  
    [0.25, 0.25, 0.25, 0.25]   
]

# 消费中的国内外产品替代参数 gamma_c (Substitution Parameter gamma_c in Consumption)
# 对应 tex 公式(3) 中的 gamma_cj
GAMMA_C_PARAMS = [
    [0.7, 0.6],  
    [0.65, 0.7]    
]

# 消费中的国内外产品替代弹性 rho_c (Substitution Elasticity rho_c in Consumption)
# 对应 tex 公式(3) 中的 rho_cj
RHO_C_PARAMS = [
    [-0.3, -0.25],  
    [-0.28, -0.32]  
]

# 价格调整速度参数 tau (Price Adjustment Speed tau)
# 对应 tex 公式(16) 中的 tau，控制价格对供求缺口的反应速度
TAU_PARAMS = [0.005, 0.005]

class SupplyChainSimulation:
    """
    两国双产业链对抗模拟
    该类封装了整个经济模型的动态演化过程，包括初始化、迭代更新和数据记录。
    """
    
    def __init__(self):
        """初始化模拟器，设置模型参数和初始状态。
        
        初始化过程包括：
        1. 设置外生参数（行业数量、要素数量、技术参数等）
        2. 初始化两国的经济状态（价格、数量、收入等）
        3. 准备历史数据记录容器
        4. 设置动画相关参数
        
        这些参数基于论文中的标定值，反映了现实经济的基本特征。
        """
        self.Nl = Nl
        self.Ml = Ml 
        self.M = M
        self.A = A_PARAMS
        self.alpha = ALPHA_PARAMS
        self.gamma = GAMMA_PARAMS
        self.rho = RHO_PARAMS
        self.beta = BETA_PARAMS
        self.gamma_c = GAMMA_C_PARAMS
        self.rho_c = RHO_C_PARAMS
        self.tau = TAU_PARAMS
        self.initial_export = INITIAL_EXPORT
        
        # 存储历史数据
        # -----------------------------------------------------------------------------
        # 模型内生变量 (Endogenous Variables) - 历史数据存储
        # 这些变量的值在模型内部通过计算得出，并在每个时间步更新。
        # -----------------------------------------------------------------------------
        self.history = {
            'Y': [[] for _ in range(2)],       # 各行业总产出 (Y_i)
            'p': [[] for _ in range(2)],       # 国内产品和要素价格 (p_t)
            'X': [[] for _ in range(2)],       # 纯本土化部门中间品投入 (X_ij)
            'L_usage': [[] for _ in range(2)], # 各行业要素使用量 (L_ik)
            'C': [[] for _ in range(2)],       # 纯本土化部门最终消费 (C_j)
            'C_I': [[] for _ in range(2)],     # 国内生产的共有部门最终消费 (C_j^I)
            'X_O': [[] for _ in range(2)],     # 进口的共有部门中间品投入 (X_ij^O)
            'C_O': [[] for _ in range(2)],     # 进口的共有部门最终消费 (C_j^O)
            'I': [[] for _ in range(2)],       # 家庭总收入 (I)
            'Export': [[] for _ in range(2)],  # 实际出口量 (Export_t)
            'Cost': [[] for _ in range(2)],    # 各行业生产成本 (M_i)
            'Utility': [[] for _ in range(2)]  # 消费者效用 (U)
        }
        
        self.pre_shock_state = None
        self.initialize_state()
    
    def initialize_state(self):
        """初始化模型的初始状态，包括所有内生变量的期初值。
        
        初始状态设定基于均衡假设，所有变量都设为合理的初始值：
        - 价格向量：所有商品和要素价格初始化为接近1的水平
        - 数量矩阵：基于技术参数和需求参数的合理初值
        - 收入水平：基于要素禀赋和价格的初始收入
        - 出口配额：反映国际贸易的初始状态
        
        这些初值为模型的动态演化提供了稳定的起点。
        """
        self.state = {}
        
        for l in range(2):
            Nl_l = self.Nl[l]
            Ml_l = self.Ml[l]
            
            self.state[l] = {
                # --- 内生变量初始值 ---
                # 纯本土化部门中间品投入 (X_ij, j <= M_l)
                'X': np.array([
                    [1.5, 1.2],
                    [1.2, 1.5],
                    [1.3, 1.1],
                    [1.1, 1.3]
                ])[:Nl_l, :Ml_l],
                
                # 国内外共有部门的国内中间品投入 (X_ij^I, j > M_l)
                'X_I': np.array([
                    [1.6, 1.3],
                    [1.3, 1.6],
                    [1.4, 1.2],
                    [1.2, 1.4]
                ])[:Nl_l, :Nl_l - Ml_l],
                
                # 国内外共有部门的国外中间品投入 (X_ij^O, j > M_l)
                'X_O': np.array([
                    [0.8, 0.6],
                    [0.6, 0.8],
                    [0.7, 0.5],
                    [0.5, 0.7]
                ])[:Nl_l, :Nl_l - Ml_l],
                
                # 生产要素使用量 (L_ik)
                'L_usage': np.array([
                    [5.0, 4.5],
                    [4.5, 5.0],
                    [4.8, 4.8],
                    [5.0, 5.0]
                ])[:Nl_l, :self.M],
                
                # 最终消费量 (C_j, C_j^I, C_j^O)
                'C': np.array([4.0, 3.5])[:Ml_l],
                'C_I': np.array([3.5, 3.2])[:Nl_l - Ml_l],
                'C_O': np.array([1.5, 1.8])[:Nl_l - Ml_l],
                
                # 价格变量 (对数值形式)
                'ln_P': np.array([0.0, 0.1, -0.05, 0.05])[:Nl_l],         # 纯本土化部门产品价格 (ln P_j)
                'ln_P_I': np.array([0.0, 0.1, -0.05, 0.05])[:Nl_l],       # 国内共有部门产品价格 (ln P_j^I)
                'ln_P_O': np.array([0.2, 0.15])[:Nl_l - Ml_l],     # 国外竞品价格 (ln P_j^O), 外生
                'ln_P_factors': np.array([0.0, 0.05])[:self.M], # 生产要素价格 (ln P_{N+k})
                
                # --- 外生变量 ---
                # 要素存量 (L_k^D), 假设为固定供给
                'L': np.array([100.0, 100.0])[:self.M],
                
                # 出口初始需求 (Export_t), 外生冲击来源之一
                'Export': np.array(self.initial_export[l])[:Nl_l],
            }
            
            #计算初始产出
            self.state[l]['Y'] = np.zeros(Nl_l)
            for i in range(Nl_l):
                self.state[l]['Y'][i] = self.production_function(l, i)
            
            #计算初始收入
            self.update_income(l)
    
    def production_function(self, l: int, i: int) -> float:
        """计算单个行业的产出 Y_i。
        对应 Tex 公式 (1)。
        
        生产函数为嵌套CES形式：
        Y_i = A_i × [∏_{j=1}^{M_l} (X_{ij}/α_{ij})^{α_{ij}} × 
              ∏_{j=M_l+1}^{N_l} [(γ_{ij}X_{ij}^I)^{ρ_{ij}} + ((1-γ_{ij})X_{ij}^O)^{ρ_{ij}}]^{α_{ij}/ρ_{ij}} × 
              ∏_{k=1}^M (L_{ik}/α_{i,k+N_l})^{α_{i,k+N_l}}]
        
        其中：
        - A_i为全要素生产率
        - X_{ij}为中间品投入
        - L_{ik}为要素投入
        - α, γ, ρ为技术参数
        
        Args:
            l: 国家索引 (0或1)
            i: 行业索引 (0到N_l-1)
            
        Returns:
            float: 行业i的总产出
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        
        A_i = self.A[l][i]
        output = A_i
        
        #纯本土化部门投入
        for j in range(Ml_l):
            alpha_ij = self.alpha[l][i][j]
            X_ij = state['X'][i, j]
            if alpha_ij > 0 and X_ij > 0:
                output *= X_ij ** alpha_ij
        
        #国内外共有部门投入
        for j in range(Nl_l - Ml_l):
            alpha_ij = self.alpha[l][i][Ml_l + j]
            gamma_ij = self.gamma[l][i][Ml_l + j]  
            rho_ij = self.rho[l][i][Ml_l + j]
            
            X_I_ij = state['X_I'][i, j]
            X_O_ij = state['X_O'][i, j]
            
            if alpha_ij > 0:
                term1 = (gamma_ij * X_I_ij) ** rho_ij
                term2 = ((1 - gamma_ij) * X_O_ij) ** rho_ij
                ces_term = (term1 + term2) ** (alpha_ij / rho_ij)
                output *= ces_term
        
        #生产要素投入
        for k in range(self.M):
            alpha_ik = self.alpha[l][i][Nl_l + k]
            L_ik = state['L_usage'][i, k]
            if alpha_ik > 0 and L_ik > 0:
                output *= L_ik ** alpha_ik
        
        return output
    
    def cost_function(self, l: int, i: int) -> float:
        """计算单个行业的总成本 M_i。
        对应 Tex 公式 (2)。
        
        成本函数包括三部分：
        1. 纯本土化部门中间品成本：∑_{j=1}^{M_l} P_j X_{ij}
        2. 国内外共有部门中间品成本：∑_{j=M_l+1}^{N_l} (P_j^I X^I_{ij} + P_j^O X_{ij}^O)
        3. 生产要素成本：∑_{k=1}^M P_{k+N} L_{ik}
        
        Args:
            l: 国家索引 (0或1)
            i: 行业索引 (0到N_l-1)
            
        Returns:
            float: 行业i的总生产成本
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        cost = 0
        
        #纯本土化部门中间品成本
        for j in range(Ml_l):
            P_j = np.exp(state['ln_P'][j])
            X_ij = state['X'][i, j]
            cost += P_j * X_ij
        
        #国内外共有部门中间品成本
        for j in range(Nl_l - Ml_l):
            P_I_j = np.exp(state['ln_P_I'][Ml_l + j])
            P_O_j = np.exp(state['ln_P_O'][j])
            X_I_ij = state['X_I'][i, j]
            X_O_ij = state['X_O'][i, j]
            cost += P_I_j * X_I_ij + P_O_j * X_O_ij
        
        #生产要素成本
        for k in range(self.M):
            P_k = np.exp(state['ln_P_factors'][k])
            L_ik = state['L_usage'][i, k]
            cost += P_k * L_ik
        
        return cost
    
    def utility_function(self, l: int,state:dict=None) -> float:
        """计算代表性消费者的总效用 U。
        对应 Tex 公式 (3)。
        
        效用函数为嵌套CES形式：
        U = ∏_{j=1}^{M_l} (C_j/β_j)^{β_j} × ∏_{j=M_l+1}^{N_l} [(γ_{cj}C_j^I)^{ρ_{cj}} + ((1-γ_{cj})C_j^O)^{ρ_{cj}}]^{β_j/ρ_{cj}}
        
        Args:
            l: 国家索引 (0或1)
            state: 状态变量字典
        Returns:
            float: 代表性消费者的总效用水平
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        if state==None:
            state = self.state[l]
        utility = 1.0
        
        #纯本土化部门消费的效用
        for j in range(Ml_l):
            beta_j = self.beta[l][j]
            C_j = state['C'][j]
            if beta_j > 0 and C_j > 0:
                utility *= (C_j / beta_j) ** beta_j
        
        #国内外共有部门消费的效用
        for j in range(Nl_l - Ml_l):
            beta_j = self.beta[l][Ml_l + j]
            gamma_cj = self.gamma_c[l][j]
            rho_cj = self.rho_c[l][j]
            C_I_j = state['C_I'][j]
            C_O_j = state['C_O'][j]
            if C_I_j==0:
                C_I_j = 1e-10
            if C_O_j==0:
                C_O_j = 1e-10
            
            if beta_j > 0:
                term1 = (gamma_cj * C_I_j) ** rho_cj
                term2 = ((1 - gamma_cj) * C_O_j) ** rho_cj
                ces_term = (term1 + term2) ** (beta_j / rho_cj)
                utility *= ces_term
        
        return utility
        
    def income_function(self, l: int) -> float:
        """计算家庭部门总收入 I。
        对应 Tex 公式 (4)。
        
        家庭收入来源于要素供给：
        I = ∑_{k=1}^M P_{i,N+k} L_k^D
        其中 L_k^D = ∑_{i=1}^{N_l} L_{ik} 为要素k的总需求量
        
        Args:
            l: 国家索引 (0或1)
            
        Returns:
            float: 家庭部门总收入
        """
        state = self.state[l]
        income = 0
        for k in range(self.M):
            factor_price = np.exp(state['ln_P_factors'][k])
            total_factor_demand = self.factor_demand(l, k)
            income += factor_price * total_factor_demand
        return income
    
    def factor_demand(self, l: int, k: int) -> float:
        """计算单个生产要素的总需求 L_k^D。
        对应 Tex 公式 (5)。
        
        要素总需求为各行业需求之和：
        L_k^D = ∑_{i=1}^{N_l} L_{ik}
        
        Args:
            l: 国家索引 (0或1)
            k: 要素索引 (0到M-1)
            
        Returns:
            float: 要素k的总需求量
        """
        Nl_l = self.Nl[l]
        state = self.state[l]
        total_demand = 0
        for i in range(Nl_l):
            total_demand += state['L_usage'][i, k]
        return total_demand
    
    def compute_theta_production(self, l: int) -> np.ndarray:
        """计算生产中对国内产品的使用比例 theta_ij。
        对应 Tex 公式 (6)。
        
        对于国内外共有部门j，计算行业i使用国内产品的比例：
        θ_{t;ij} = (γ_{ij}X_{t;ij}^I)^{ρ_{ij}} / [(γ_{ij}X_{t;ij}^I)^{ρ_{ij}} + ((1-γ_{ij})X_{t;ij}^O)^{ρ_{ij}}]
        
        Args:
            l: 国家索引 (0或1)
            
        Returns:
            np.ndarray: 形状为(N_l, N_l-M_l)的矩阵，表示各行业对各共有部门国内产品的使用比例
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        
        theta = np.zeros((Nl_l, Nl_l - Ml_l))
        
        for i in range(Nl_l):
            for j in range(Nl_l - Ml_l):
                gamma_ij = self.gamma[l][i][Ml_l + j]
                rho_ij = self.rho[l][i][Ml_l + j]
                X_I_ij = state['X_I'][i, j]
                X_O_ij = state['X_O'][i, j]
                
                numerator = (gamma_ij * X_I_ij) ** rho_ij
                denominator = numerator + ((1 - gamma_ij) * X_O_ij) ** rho_ij
                if denominator > 0:
                    theta[i, j] = numerator / denominator
                else:
                    theta[i, j] = gamma_ij   #####分母为0的设定
                
        return theta
    
    def compute_lambda(self, l: int, theta: np.ndarray) -> np.ndarray:
        """计算成本最小化问题中的拉格朗日乘子 lambda_i。
        对应 Tex 公式 (7)。
        
        拉格朗日乘子反映了技术和价格条件下的成本结构：
        λ_{t;i} = A_i^{-1} × ∏_{j=1}^{M_l}(α_{ij}/P_{t;j})^{-α_{ij}} × 
                  ∏_{j=M_l+1}^{N_l}[(α_{ij}γ_{ij}θ_{t;ij}/P_{t;j}^I)^{ρ_{ij}} + (α_{ij}(1-γ_{ij})(1-θ_{t;ij})/P_{t;j}^O)^{ρ_{ij}}]^{-α_{ij}/ρ_{ij}} ×
                  ∏_{j=1}^{M}(α_{i,j+N_l}/P_{t;j+N_l})^{-α_{ij}}
        
        Args:
            l: 国家索引 (0或1)
            theta: 生产中国内产品使用比例矩阵
            
        Returns:
            np.ndarray: 各行业的拉格朗日乘子向量
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        
        lambda_vals = np.zeros(Nl_l)
        
        for i in range(Nl_l):
            A_i = self.A[l][i]
            lambda_i = 1.0 / A_i
            
            #纯本土化部门
            for j in range(Ml_l):
                alpha_ij = self.alpha[l][i][j]
                if alpha_ij > 0:
                    P_j = np.exp(state['ln_P'][j])
                    变量=alpha_ij/P_j
                    print(f"纯本土化部门P_j: {P_j}")
                    print(f"变量: {变量}")
                    if P_j==0:
                        P_j = 1e-10
                    if math.isinf(P_j) or math.isnan(P_j):
                        print("P_j异常，设为最大值-1")
                        P_j = sys.float_info.max - 1
                    if  math.isinf(变量) or math.isnan(变量):
                        print("变量异常，设为最大值-1")
                        变量 = sys.float_info.max - 1
                    lambda_i *= (alpha_ij / P_j) ** (-alpha_ij)
            
            #国内外共有部门
            for j in range(Nl_l - Ml_l):
                alpha_ij = self.alpha[l][i][Ml_l + j]
                if alpha_ij > 0:
                    P_I_j = np.exp(state['ln_P_I'][Ml_l + j])
                    P_O_j = np.exp(state['ln_P_O'][j])
                    gamma_ij = self.gamma[l][i][Ml_l + j]
                    rho_ij = self.rho[l][i][Ml_l + j]
                    theta_ij = theta[i, j]
                    # 计算 除0 解决
                    变量1=alpha_ij * gamma_ij * theta_ij / P_I_j
                    变量2=alpha_ij * (1 - gamma_ij) * (1 - theta_ij) / P_O_j
                    if 变量1 == 0:
                        变量1 = 1e-10
                    if 变量2 == 0:
                        变量2 = 1e-10

                    if P_I_j==0:
                        P_I_j = 1e-10
                    if P_O_j==0:
                        P_O_j = 1e-10
                    
                    term1 = (alpha_ij * gamma_ij * theta_ij / P_I_j) ** rho_ij
                    term2 = (alpha_ij * (1 - gamma_ij) * (1 - theta_ij) / P_O_j) ** rho_ij
                    变量3=term1+term2
                    if 变量3==0:
                        print("term1+term2为0，设为1e-10")
                        变量3=1e-10
                    ces_term = 变量3 ** (-alpha_ij / rho_ij)
                    lambda_i *= ces_term
            
            #生产要素
            for j in range(self.M):
                alpha_ij = self.alpha[l][i][Nl_l + j]
                if alpha_ij > 0:
                    P_factor_j = np.exp(state['ln_P_factors'][j])
                    变量=alpha_ij/P_factor_j
                    print(f"生产要素P_factor_j: {P_factor_j}")
                    print(f"变量: {变量}")
                    if P_factor_j==0:
                        P_factor_j = 1e-10
                    if  math.isinf(变量) or math.isnan(变量):
                        print("变量异常，设为最大值-1")
                        变量 = sys.float_info.max - 1
                    
                    lambda_i *= (alpha_ij / P_factor_j) ** (-alpha_ij)
            
            lambda_vals[i] = lambda_i
            
        return lambda_vals
    
    def compute_demand_adjustments(self, l: int, theta: np.ndarray, lambda_vals: np.ndarray) -> Dict:
        """计算生产者(行业)对中间品和要素的需求调整量(对数变化)。
        
        基于成本最小化条件，计算各类投入品的需求调整：
        - delta_x:   纯本土化中间品需求调整, 对应 Tex 公式 (8)
          Δx_{D,ij} = log α_{ij} + log λ_{t;i} - log P_{t;j} + log Y_t - log X_{t;ij}
        - delta_x_I: 国内共有品需求调整, 对应 Tex 公式 (9)
          Δx^I_{D,ij} = log α_{ij} + log λ_{t;i} + log θ_{t;ij} + log Y_t - log P^I_{t;j} - log X^I_{t;ij}
        - delta_x_O: 国外共有品需求调整, 对应 Tex 公式 (10)
          Δx^O_{D,ij} = log α_{ij} + log λ_{t;i} + log(1-θ_{t;ij}) + log Y_t - log P^O_{t;j} - log X^O_{t;ij}
        - delta_L:   生产要素需求调整, 对应 Tex 公式 (11)
          Δx_{D,i,N_L+j} = log α_{i,N_l+j} + log λ_{t;i} - log P_{t;N_l+j} + log Y_t - log L_{t;ij}
        
        Args:
            l: 国家索引 (0或1)
            theta: 生产中国内产品使用比例矩阵
            lambda_vals: 拉格朗日乘子向量
            
        Returns:
            Dict: 包含各类投入品需求调整量的字典
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        
        #公式8:纯本土化部门中间品需求调整量
        delta_x = np.zeros((Nl_l, Ml_l))
        for i in range(Nl_l):
            for j in range(Ml_l):
                alpha_ij = self.alpha[l][i][j]
                if alpha_ij > 0:
                    lambda_i = lambda_vals[i]
                    Y_i = state['Y'][i]
                    X_ij = state['X'][i, j]
                    
                    if lambda_i > 0 and Y_i > 0 and X_ij > 0:
                        delta_x[i, j] = (np.log(alpha_ij) + np.log(lambda_i) 
                                       - state['ln_P'][j] + np.log(Y_i) - np.log(X_ij))
        
        #公式9:国内外共有部门的国内中间品需求调整量
        delta_x_I = np.zeros((Nl_l, Nl_l - Ml_l))
        for i in range(Nl_l):
            for j in range(Nl_l - Ml_l):
                alpha_ij = self.alpha[l][i][Ml_l + j]
                if alpha_ij > 0:
                    lambda_i = lambda_vals[i]
                    theta_ij = theta[i, j]
                    Y_i = state['Y'][i]
                    X_I_ij = state['X_I'][i, j]
                    
                    if lambda_i > 0 and theta_ij > 0 and Y_i > 0 and X_I_ij > 0:
                        delta_x_I[i, j] = (np.log(alpha_ij) + np.log(lambda_i)
                                         + np.log(theta_ij) + np.log(Y_i)
                                         - state['ln_P_I'][Ml_l + j] - np.log(X_I_ij))
        
        #公式10:国内外共有部门的国外中间品需求调整量
        delta_x_O = np.zeros((Nl_l, Nl_l - Ml_l))
        for i in range(Nl_l):
            for j in range(Nl_l - Ml_l):
                alpha_ij = self.alpha[l][i][Ml_l + j]
                if alpha_ij > 0:
                    lambda_i = lambda_vals[i]
                    theta_ij = theta[i, j]
                    Y_i = state['Y'][i]
                    X_O_ij = state['X_O'][i, j]
                    
                    if lambda_i > 0 and (1 - theta_ij) > 0 and Y_i > 0 and X_O_ij > 0:
                        delta_x_O[i, j] = (np.log(alpha_ij) + np.log(lambda_i)
                                         + np.log(1 - theta_ij) + np.log(Y_i)
                                         - state['ln_P_O'][j] - np.log(X_O_ij))
        
        #公式11:生产要素需求调整量
        delta_L = np.zeros((Nl_l, self.M))
        for i in range(Nl_l):
            for j in range(self.M):
                alpha_ij = self.alpha[l][i][Nl_l + j]
                if alpha_ij > 0:
                    lambda_i = lambda_vals[i]
                    Y_i = state['Y'][i]
                    L_ij = state['L_usage'][i, j]
                    
                    if lambda_i > 0 and Y_i > 0 and L_ij > 0:
                        delta_L[i, j] = (np.log(alpha_ij) + np.log(lambda_i)
                                       - state['ln_P_factors'][j] + np.log(Y_i) - np.log(L_ij))
        
        return {'delta_x': delta_x, 'delta_x_I': delta_x_I, 'delta_x_O': delta_x_O, 'delta_L': delta_L}
    
    def compute_theta_consumption(self, l: int) -> np.ndarray:
        """计算消费中对国内产品的使用比例 theta_cj。
        对应 Tex 公式 (12)。
        
        对于国内外共有部门j，计算家庭部门消费国内产品的比例：
        θ_{t;cj} = (γ_{cj}C_{t;j}^I)^{ρ_{cj}} / [(γ_{cj}C_{t;j}^I)^{ρ_{cj}} + ((1-γ_{cj})C_{t;j}^O)^{ρ_{cj}}]
        
        Args:
            l: 国家索引 (0或1)
            
        Returns:
            np.ndarray: 形状为(N_l-M_l,)的向量，表示家庭部门对各共有部门国内产品的消费比例
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        theta_c = np.zeros(Nl_l - Ml_l)
        
        for j in range(Nl_l - Ml_l):
            gamma_cj = self.gamma_c[l][j]
            rho_cj = self.rho_c[l][j]
            C_I_j = state['C_I'][j]
            C_O_j = state['C_O'][j]
            # 避免底数为0
            if C_I_j == 0:
                C_I_j = 1e-10
            if C_O_j == 0:
                C_O_j = 1e-10
            
            numerator = (gamma_cj * C_I_j) ** rho_cj
            denominator = numerator + ((1 - gamma_cj) * C_O_j) ** rho_cj
            if denominator > 0:
                theta_c[j] = numerator / denominator
            else:
                theta_c[j] = gamma_cj   #####分母为0的设定
            
        return theta_c
    
    def compute_consumption_adjustments(self, l: int, theta_c: np.ndarray) -> Dict:
        """计算消费者对最终产品的需求调整量(对数变化)。
        
        基于效用最大化条件，计算各类消费品的需求调整：
        - delta_c:   纯本土化产品消费调整, 对应 Tex 公式 (13)
          Δc_{D,j} = log β_{ij} + log I_{t} - log P_{t;j} - log C_{t;j}
        - delta_c_I: 国内共有品消费调整, 对应 Tex 公式 (14)
          Δc^I_{D,j} = log β_{j} + log I_{t} + log θ_{t;ij} - log P^I_{t;j} - log C^I_{t;j}
        - delta_c_O: 国外共有品消费调整, 对应 Tex 公式 (15)
          Δc^O_{D,j} = log β_{j} + log I_{t} + log(1-θ_{t;cj}) - log P^O_{t;j} - log C^O_{t;j}
        
        Args:
            l: 国家索引 (0或1)
            theta_c: 消费中国内产品使用比例向量
            
        Returns:
            Dict: 包含各类消费品需求调整量的字典
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        
        #公式13:纯本土化部门产品的消费需求调整
        delta_c = np.zeros(Ml_l)
        for j in range(Ml_l):
            beta_j = self.beta[l][j]
            I_val = state['I']
            C_j = state['C'][j]
            
            if beta_j > 0 and I_val > 0 and C_j > 0:
                delta_c[j] = (np.log(beta_j) + np.log(I_val) - state['ln_P'][j] - np.log(C_j))
        
        #公式14:国内外共有部门中对国内产品的消费需求调整
        delta_c_I = np.zeros(Nl_l - Ml_l)
        for j in range(Nl_l - Ml_l):
            beta_j = self.beta[l][Ml_l + j]
            I_val = state['I']
            theta_cj = theta_c[j]
            C_I_j = state['C_I'][j]
            
            if beta_j > 0 and I_val > 0 and theta_cj > 0 and C_I_j > 0:
                delta_c_I[j] = (np.log(beta_j) + np.log(I_val) + np.log(theta_cj) 
                               - state['ln_P_I'][Ml_l + j] - np.log(C_I_j))
        
        #公式15:国内外共有部门中对国外产品的消费需求调整
        delta_c_O = np.zeros(Nl_l - Ml_l)
        for j in range(Nl_l - Ml_l):
            beta_j = self.beta[l][Ml_l + j]
            I_val = state['I']
            theta_cj = theta_c[j]
            C_O_j = state['C_O'][j]
            
            if beta_j > 0 and I_val > 0 and (1 - theta_cj) > 0 and C_O_j > 0:
                delta_c_O[j] = (np.log(beta_j) + np.log(I_val) + np.log(1 - theta_cj) 
                               - state['ln_P_O'][j] - np.log(C_O_j))
        
        return {'delta_c': delta_c, 'delta_c_I': delta_c_I, 'delta_c_O': delta_c_O}
    
    def update_prices(self, l: int, demand_adj: Dict, consumption_adj: Dict) -> np.ndarray:
        """根据供求缺口更新国内产品和要素的价格。
        对应 Tex 公式 (16)。
        
        价格调整机制基于供求缺口：
        Δp_t = Diag(τ) × [(X_t^T ∘ exp(Δx_D)^T)1_{N_l} + C ∘ exp(Δc_D) + Export_t - Y_t]
        
        其中：
        - τ为价格调整速度参数向量
        - ∘表示逐元素相乘
        - 正的超额需求导致价格上涨，负的超额需求导致价格下跌
        
        Args:
            l: 国家索引 (0或1)
            demand_adj: 生产者需求调整量字典
            consumption_adj: 消费者需求调整量字典
            
        Returns:
            np.ndarray: 价格变化量向量(对数形式)
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        
        X_t = np.zeros((Nl_l, Nl_l + self.M))
        X_t[:, :Ml_l] = state['X']  #纯本土化部门
        X_t[:, Ml_l:Nl_l] = state['X_I']  #国内外共有部门
        X_t[:, Nl_l:] = state['L_usage']  #生产要素
        
        delta_x_D = np.zeros((Nl_l, Nl_l + self.M))
        delta_x_D[:, :Ml_l] = demand_adj['delta_x']
        delta_x_D[:, Ml_l:Nl_l] = demand_adj['delta_x_I']
        delta_x_D[:, Nl_l:] = demand_adj['delta_L']
        
        X_t_transpose = X_t.T
        exp_delta_x_D_transpose = np.exp(delta_x_D.T)
        intermediate_demand_matrix = X_t_transpose * exp_delta_x_D_transpose
        ones_Nl = np.ones(Nl_l)
        total_intermediate = intermediate_demand_matrix @ ones_Nl
        
        # t 时期家庭部门对国内部门产品的实际消费量
        C_t = np.zeros(Nl_l + self.M)
        C_t[:Ml_l] = state['C']
        C_t[Ml_l:Nl_l] = state['C_I']
        
        delta_c_D = np.zeros(Nl_l + self.M)
        delta_c_D[:Ml_l] = consumption_adj['delta_c']
        delta_c_D[Ml_l:Nl_l] = consumption_adj['delta_c_I']
        
        consumption_demand = C_t * np.exp(delta_c_D)
        
        Export_t = np.zeros(Nl_l + self.M)
        Export_t[:Nl_l] = state['Export']
        
        Y_t = np.concatenate([state['Y'], state['L']])
        
        total_demand = total_intermediate + consumption_demand + Export_t
        excess_demand = total_demand - Y_t
        
        tau_vector = np.full(Nl_l + self.M, self.tau[l])
        price_changes = tau_vector * excess_demand
        
        return price_changes

    def update_quantities(self, l: int, demand_adj: Dict, consumption_adj: Dict):
        """根据供求缺口和配给原则，更新国内产品的实际交易量。
        
        在非出清市场环境下，实际交易量通过配给机制确定：
        - 更新中间品和要素的实际使用量 X_{t+1}, L_{t+1}, 对应 Tex 公式 (17)
          X_{t+1} = (1_{N_l}Y_t^T / [1_{N_l}((X_t^T ∘ exp(Δx_D))^T 1_N + C_t ∘ exp(Δc_D))^T + Export_t] ∨ 1_{N_l×(N_l+M)}) ∘ (X_t ∘ exp(Δx_D))
        - 更新最终消费品的实际消费量 C_{t+1}, 对应 Tex 公式 (18)
          C_{t+1} = (Y_t / [((X_t^T ∘ exp(Δx_D))^T 1_N + C_t ∘ exp(Δc_D)) + Export_t] ∨ 1_{N+M}) ∘ (C_t ∘ exp(Δc_D))
        - 根据国内市场出清情况，更新实际出口量, 对应 Tex 公式 (19)
          E_t = (Y_t / [((X_t^T ∘ exp(Δx_D))^T 1_N + C_t ∘ exp(Δc_D)) + Export_t] ∨ 1_{N+M}) ∘ Export_t
        
        其中∨表示逐元素取最小值，确保配给因子不超过1
        
        Args:
            l: 国家索引 (0或1)
            demand_adj: 生产者需求调整量字典
            consumption_adj: 消费者需求调整量字典
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        
        X_t = np.zeros((Nl_l, Nl_l + self.M))
        X_t[:, :Ml_l] = state['X']
        X_t[:, Ml_l:Nl_l] = state['X_I']
        X_t[:, Nl_l:] = state['L_usage']
        
        delta_x_D = np.zeros((Nl_l, Nl_l + self.M))
        delta_x_D[:, :Ml_l] = demand_adj['delta_x']
        delta_x_D[:, Ml_l:Nl_l] = demand_adj['delta_x_I']
        delta_x_D[:, Nl_l:] = demand_adj['delta_L']
        
        C_t = np.zeros(Nl_l + self.M)
        C_t[:Ml_l] = state['C']
        C_t[Ml_l:Nl_l] = state['C_I']
        
        delta_c_D = np.zeros(Nl_l + self.M)
        delta_c_D[:Ml_l] = consumption_adj['delta_c']
        delta_c_D[Ml_l:Nl_l] = consumption_adj['delta_c_I']
        
        Export_t = np.zeros(Nl_l + self.M)
        Export_t[:Nl_l] = state['Export']
        
        Y_t = np.concatenate([state['Y'], state['L']])
        
        #计算计划需求
        planned_X = X_t * np.exp(delta_x_D)  
        planned_C = C_t * np.exp(delta_c_D) 
        
        #计算总需求
        X_t_transpose = X_t.T
        exp_delta_x_D_transpose = np.exp(delta_x_D.T)
        intermediate_demand_matrix = X_t_transpose * exp_delta_x_D_transpose
        ones_Nl = np.ones(Nl_l)
        total_intermediate = intermediate_demand_matrix @ ones_Nl
        total_demand = total_intermediate + planned_C + Export_t
        
        # rationing_factors = np.minimum(Y_t / total_demand, 1.0)
        rationing_factors = Y_t/total_demand
        
        #更新数量
        print(f"planned_X: {planned_X}, rationing_factors: {rationing_factors}")
        new_X = planned_X * rationing_factors.reshape(1, -1)  # 广播到(Nl × (Nl + M))
        new_C = planned_C * rationing_factors
        print(f"更新数量 new_X: {new_X}")
        print(f"更新数量 new_C: {new_C}")
        
        #更新状态
        state['X'] = new_X[:, :Ml_l]
        state['X_I'] = new_X[:, Ml_l:Nl_l]
        state['L_usage'] = new_X[:, Nl_l:]
        state['C'] = new_C[:Ml_l]
        state['C_I'] = new_C[Ml_l:Nl_l]
        
        #更新出口 (公式19)
        state['Export'] = Export_t[:Nl_l] * rationing_factors[:Nl_l]
        
        #处理国外竞品数量
        state['X_O'] = state['X_O'] * np.exp(demand_adj['delta_x_O'])
        state['C_O'] = state['C_O'] * np.exp(consumption_adj['delta_c_O'])

    def update_foreign_goods(self, l: int, demand_adj: Dict, consumption_adj: Dict):
        """根据国际收支平衡原则，更新对国外竞品的实际购买量。
        
        国外竞品购买受出口收入约束，通过配给机制分配：
        - 更新国外中间品使用量 X^O_{t+1}, 对应 Tex 公式 (20)
          X^O_{t+1} = (EI_t / [1_{N_l}^T (X^O_t ∘ exp(Δx_D^O)) exp(P^O_t) + (C^O_t ∘ exp(Δc_D^O))^T exp(P^O_t)] ∨ 1) × (X^O_t ∘ exp(Δx_D^O))
        - 更新国外消费品购买量 C^O_{t+1}, 对应 Tex 公式 (21)
          C^O_{t+1} = (EI_t / [1_{N_l}^T (X^O_t ∘ exp(Δx_D^O)) exp(p^O_t) + (C^O_t ∘ exp(Δc_D^O))^T exp(P^O_t)] ∨ 1) × (C_t^O ∘ exp(Δc_D^O))
        
        其中EI_t = E_t^T P_t为实际出口收入
        
        Args:
            l: 国家索引 (0或1)
            demand_adj: 生产者需求调整量字典
            consumption_adj: 消费者需求调整量字典
        """
        Nl_l = self.Nl[l]
        Ml_l = self.Ml[l]
        state = self.state[l]
        print(f"state['ln_P']: {state['ln_P']}")
        export_income = np.dot(state['Export'], np.exp(state['ln_P']))
            
        planned_X_O = state['X_O'] * np.exp(demand_adj['delta_x_O'])  #国外中间品计划需求
        planned_C_O = state['C_O'] * np.exp(consumption_adj['delta_c_O'])  #国外消费品计划需求
        
        #国外竞品价格
        print(f"国外竞品价格: {state['ln_P_O']}")
        foreign_prices = np.exp(state['ln_P_O'])
        
        #国外竞品的计划总支出
        intermediate_expenditure = np.sum(planned_X_O * foreign_prices.reshape(1, -1))
        #国外消费品支出
        consumption_expenditure = np.dot(planned_C_O, foreign_prices)
        total_foreign_expenditure = intermediate_expenditure + consumption_expenditure  # 计划总支出
        
        #配给因子
        if total_foreign_expenditure > 0:
            rationing_factor = min(export_income / total_foreign_expenditure, 1.0)
        else:
            rationing_factor = 1.0
        
        #更新国外竞品实际使用量
        state['X_O'] = planned_X_O * rationing_factor  #国外中间品实际用量
        state['C_O'] = planned_C_O * rationing_factor  #国外消费品实际用量
    
    def update_output(self, l: int):
        """根据更新后的实际投入量，重新计算各行业的产出。
        对应 Tex 公式 (22)。
        
        产出更新基于生产函数：
        Y_{t+1} = (G_1(A_1,X_{t+1;1,·}), ..., G_{N_l}(A_{N_l},X_{t+1;N_l,·}); L_1, ..., L_M)^T
        
        其中X_{t+1;i,·}表示矩阵X_t的第i个行向量，包含行业i的所有投入品使用量
        
        Args:
            l: 国家索引 (0或1)
        """
        Nl_l = self.Nl[l]
        state = self.state[l]
        
        for i in range(Nl_l):
            state['Y'][i] = self.production_function(l, i)
    
    def update_income(self, l: int):
        """根据更新后的要素使用量和价格，更新家庭总收入。
        对应 Tex 公式 (23)。
        
        家庭收入更新方程：
        I_{t+1} = 1_{N_l}^T X_{t+1;·,N_l+1:N_l+M} exp(p_t)_{N_l+1:N_l+M}
        
        其中：
        - X_{t+1;·,N_l+1:N_l+M}为要素使用量矩阵的最后M列
        - exp(p_t)_{N_l+1:N_l+M}为要素价格向量
        
        Args:
            l: 国家索引 (0或1)
        """
        state = self.state[l]
        
        factor_usage = state['L_usage']  
        
        factor_prices = np.exp(state['ln_P_factors'])  
        
        ones_Nl = np.ones(factor_usage.shape[0])
        
        total_factor_usage = ones_Nl @ factor_usage  
        
        income = np.dot(total_factor_usage, factor_prices)
        state['I'] = income
    
    def set_external_parameters(self, export_quotas: List[List[float]] = None, 
                               foreign_prices: List[List[float]] = None):
        """提供一个接口，用于在模拟运行时从外部修改外生参数。
        这对于进行情景分析和敏感性测试非常有用。
        
        外生参数包括：
        - 出口配额 Export_t：反映国外对本国产品的需求约束
        - 国外竞品价格 p_t^O：反映国际市场价格变化和贸易政策影响
        
        Args:
            export_quotas (List[List[float]], optional): 新的出口配额矩阵，形状为[2, N_l]
            foreign_prices (List[List[float]], optional): 新的国外竞品价格矩阵，形状为[2, N_l-M_l]
        """
        if export_quotas is not None:
            for l in range(2):
                if len(export_quotas[l]) == self.Nl[l]:
                    self.state[l]['Export'] = np.array(export_quotas[l])
        
        if foreign_prices is not None:
            for l in range(2):
                if len(foreign_prices[l]) == self.Nl[l] - self.Ml[l]:
                    self.state[l]['ln_P_O'] = np.log(np.array(foreign_prices[l]))
    
    def apply_shocks(self, tariff_rate: float, new_export_quotas: list):
        """对模型施加一次性的外部冲击。
        
        冲击类型：
        1. 关税冲击：通过提高国外竞品价格 p_t^O 来模拟贸易保护政策
           新价格 = 原价格 × (1 + 关税税率)
        2. 配额冲击：直接改变出口需求 Export_t，模拟贸易限制或市场准入变化
        
        这些冲击反映了国际贸易政策变化对供应链的直接影响。
        
        Args:
            tariff_rate (float): 关税税率，范围通常为0-1（如0.1表示10%关税）
            new_export_quotas (list): 新的出口配额列表，形状为[2, N_l]
        """
        #关税冲击
        for l in range(2):
            self.state[l]['ln_P_O'] += np.log(1 + tariff_rate)
        
        #配额冲击
        for l in range(2):
            self.state[l]['Export'] = np.array(new_export_quotas[l])
    
    def step(self):
        """执行模型的一个时间步迭代。这是模型动态演化的核心。
        
        迭代步骤按照论文算法执行：
        1. 计算当前状态下的国内外产品使用比例 θ
        2. 计算拉格朗日乘子 λ
        3. 计算生产者和消费者的需求调整量 Δx_D, Δc_D
        4. 根据供求缺口更新价格 Δp_t
        5. 根据配给机制更新实际交易量
        6. 更新产出和收入
        7. 记录历史数据
        
        这个过程实现了论文中方程(16)-(23)的迭代更新。
        """
        for l in range(2):
            state = self.state[l]
            
            theta = self.compute_theta_production(l)
            theta_c = self.compute_theta_consumption(l)
            lambda_vals = self.compute_lambda(l, theta)
            demand_adj = self.compute_demand_adjustments(l, theta, lambda_vals)
            consumption_adj = self.compute_consumption_adjustments(l, theta_c)
            
            price_changes = self.update_prices(l, demand_adj, consumption_adj)
            
            # 更新价格
            Nl_l = self.Nl[l]
            state['ln_P'] += price_changes[:Nl_l]
            state['ln_P_I'] = state['ln_P'].copy()
            state['ln_P_factors'] += price_changes[Nl_l:]
            
            self.update_quantities(l, demand_adj, consumption_adj)
            self.update_foreign_goods(l, demand_adj, consumption_adj)
            self.update_output(l)
            self.update_income(l)
        
        # 记录历史数据
        for l in range(2):
            state = self.state[l]
            self.history['Y'][l].append(state['Y'].copy())
            self.history['p'][l].append(np.exp(state['ln_P']).copy())
            self.history['X'][l].append(np.mean(state['X']))
            self.history['L_usage'][l].append(np.mean(state['L_usage']))
            self.history['C'][l].append(state['C'].copy())
            self.history['C_I'][l].append(state['C_I'].copy())
            self.history['X_O'][l].append(state['X_O'].copy())
            self.history['C_O'][l].append(state['C_O'].copy())
            self.history['I'][l].append(state['I'])
            self.history['Export'][l].append(state['Export'].copy())
            
            total_cost = sum(self.cost_function(l, i) for i in range(self.Nl[l]))
            utility = self.utility_function(l)
            self.history['Cost'][l].append(total_cost)
            self.history['Utility'][l].append(utility)
            
    
    def save_pre_shock_state(self):
        """保存冲击前的经济状态，用于后续的冲击影响分析。
        
        通过深拷贝当前状态，为冲击前后的对比分析提供基准。
        这对于评估政策冲击的经济影响至关重要。
        """
        import copy
        self.pre_shock_state = copy.deepcopy(self.state)
    
    def save_to_csv(self, filename_prefix="supply_chain_data"):
        """将模拟的历史数据保存到 CSV 文件中，方便后续分析。
        
        保存的数据包括：
        - 各行业产出时间序列
        - GDP（家庭收入）时间序列
        - 总成本和效用水平时间序列
        
        数据按国家分别保存在不同的CSV文件中，便于进行跨国比较分析。
        在WSL环境下，CSV格式更加通用且易于处理。
        
        Args:
            filename_prefix (str): 输出CSV文件名前缀，默认为"supply_chain_data"
        """
        for country in range(2):
            # 保存产出数据
            output_data = []
            for period in range(len(self.history['Y'][country])):
                row = {'期数': period + 1}
                for industry in range(len(self.history['Y'][country][period])):
                    row[f'行业{industry+1}产出'] = self.history['Y'][country][period][industry]
                output_data.append(row)
            
            df_output = pd.DataFrame(output_data)
            output_filename = f'{filename_prefix}_国家{country+1}_产出.csv'
            df_output.to_csv(output_filename, index=False, encoding='utf-8-sig')
            
            # 保存GDP（家庭收入）数据
            gdp_data = []
            for period in range(len(self.history['I'][country])):
                gdp_data.append({
                    '期数': period + 1, 
                    '家庭收入': self.history['I'][country][period],
                    '总成本': self.history['Cost'][country][period],
                    '效用': self.history['Utility'][country][period]
                })
            
            df_gdp = pd.DataFrame(gdp_data)
            gdp_filename = f'{filename_prefix}_国家{country+1}_GDP.csv'
            df_gdp.to_csv(gdp_filename, index=False, encoding='utf-8-sig')
            
        print(f"数据已保存到CSV文件: {filename_prefix}_国家1_产出.csv, {filename_prefix}_国家1_GDP.csv")
        print(f"                    {filename_prefix}_国家2_产出.csv, {filename_prefix}_国家2_GDP.csv")
    
    def print_final_data(self):
        """在模拟结束后，打印关键指标的最终状态和冲击前后的变化分析。
        
        输出内容包括：
        1. 冲击前状态：各项经济指标的基准值
        2. 最终状态：模拟结束时的经济指标
        3. 冲击影响分析：计算变化率，评估政策冲击的经济效应
        
        这为政策制定者提供了直观的冲击影响评估结果。
        """
        # 输出冲击前数据
        if self.pre_shock_state is not None:
            print(f"\n冲击前状态 (第{self.shock_period+1}期):")
            print("-" * 50)
            
            for l in range(2):
                print(f"\n国家{l+1} - 冲击前:")
                state = self.pre_shock_state[l]
                
                print(f"家庭收入: {state['I']:.4f}")
                # utility_pre = self.utility_function_from_state(l, state)
                utility_pre = self.utility_function(l,state)
                print(f"效用水平: {utility_pre:.4f}")
                
                print("各行业产出:")
                for i in range(len(state['Y'])):
                    print(f"  行业{i+1}: {state['Y'][i]:.4f}")
        
        # 输出最终数据
        print(f"\n最终状态 (第{len(self.history['I'][0])}期):")
        print("-" * 50)
        
        for l in range(2):
            print(f"\n国家{l+1} - 最终:")
            state = self.state[l]
            
            print(f"家庭收入: {state['I']:.4f}")
            utility_final = self.utility_function(l)
            print(f"效用水平: {utility_final:.4f}")
            
            print("各行业产出:")
            for i in range(len(state['Y'])):
                print(f"  行业{i+1}: {state['Y'][i]:.4f}")
            
            print("各行业价格:")
            prices = np.exp(state['ln_P'])
            for i in range(len(prices)):
                print(f"  行业{i+1}: {prices[i]:.4f}")
        
        # 如果有冲击前数据，计算变化量
        if self.pre_shock_state is not None:
            print(f"\n冲击影响分析:")
            print("-" * 50)
            
            for l in range(2):
                print(f"\n国家{l+1}变化量:")
                pre_state = self.pre_shock_state[l]
                final_state = self.state[l]
                
                if pre_state['I'] > 0:
                    gdp_change = ((final_state['I'] - pre_state['I']) / pre_state['I']) * 100
                    print(f"GDP变化率: {gdp_change:+.2f}%")
                    utility_pre=self.utility_function(l,pre_state)
                
                # 效用变化
                # utility_pre = self.utility_function_from_state(l, pre_state)
                # utility_pre = self.utility_function(l)
                utility_final = self.utility_function(l)
                if utility_pre > 0:
                    utility_change = ((utility_final - utility_pre) / utility_pre) * 100
                    print(f"效用变化率: {utility_change:+.2f}%")
                
                print("各行业产出变化率:")
                for i in range(len(final_state['Y'])):
                    if pre_state['Y'][i] > 0:
                        output_change = ((final_state['Y'][i] - pre_state['Y'][i]) / pre_state['Y'][i]) * 100
                        print(f"  行业{i+1}: {output_change:+.2f}%")
    
    def run_simulation(self, tariff_rate: float, new_export_quotas: list, shock_period: int = 20, total_periods: int = 50, save_animation: bool = True, animation_filename: str = "simulation_animation.mp4"):
        """运行完整的模拟过程，包括初始化、动态演化、施加冲击和结果可视化。
        
        模拟流程：
        1. 初始化经济系统状态
        2. 运行前期稳定演化（第1期到冲击期）
        3. 在指定时点施加外部冲击
        4. 观察冲击后的动态调整过程
        5. 生成动态可视化和数据分析
        
        这个过程模拟了现实中贸易政策变化对两国供应链系统的影响。
        
        Args:
            tariff_rate (float): 关税税率冲击强度
            new_export_quotas (list): 新的出口配额设定
            shock_period (int): 冲击发生的时期，默认第20期
            total_periods (int): 模拟总时期数，默认50期
            save_animation (bool): 是否保存动画，默认True
            animation_filename (str): 动画文件名，默认"simulation_animation.mp4"
            
        Returns:
            SupplyChainSimulation: 返回自身实例，便于链式调用
        """
        # 设置中文字体
        plt.rcParams['font.sans-serif']=['SimHei'] # 与前面安装的字体对应，这里是黑体
        plt.rcParams['axes.unicode_minus'] = False # 允许正常显示中文的正负号
        
        self.total_periods = total_periods
        self.shock_period = shock_period
        self.tariff_rate = tariff_rate
        self.new_export_quotas = new_export_quotas
        
        # 创建图形，2行4列布局（增加一列显示成本和效用）
        self.fig, self.axes = plt.subplots(2, 4, figsize=(20, 12))
        self.fig.suptitle('两国供应链对抗模拟 - 动态演化', fontsize=16, fontweight='bold', y=0.95)
        
        # 调整子图间距
        plt.subplots_adjust(left=0.05, bottom=0.08, right=0.95, top=0.90, wspace=0.2, hspace=0.3)
        
        # 初始化线条
        self.lines = {}
        
        # 家庭收入线条
        self.lines['gdp_1'], = self.axes[0, 0].plot([], [], 'b-', label='国家1', linewidth=2)
        self.lines['gdp_2'], = self.axes[0, 0].plot([], [], 'r-', label='国家2', linewidth=2)
        self.axes[0, 0].set_title('家庭收入', fontsize=12)
        self.axes[0, 0].legend(fontsize=10)
        self.axes[0, 0].grid(True, alpha=0.3)
        
        # 产出线条
        colors_1 = ['b-', 'b--', 'b:', 'b-.']
        colors_2 = ['r-', 'r--', 'r:', 'r-.']
        for i in range(4):
            self.lines[f'y{i+1}_1'], = self.axes[0, 1].plot([], [], colors_1[i], 
                                                              label=f'国家1-行业{i+1}', linewidth=2)
            self.lines[f'y{i+1}_2'], = self.axes[0, 1].plot([], [], colors_2[i], 
                                                              label=f'国家2-行业{i+1}', linewidth=2)
        self.axes[0, 1].set_title('各行业产出', fontsize=12)
        self.axes[0, 1].legend(fontsize=8, ncol=2, loc='upper right')
        self.axes[0, 1].grid(True, alpha=0.3)
        
        # 价格线条（所有4个行业在一张图）
        for i in range(4):
            self.lines[f'p{i+1}_1'], = self.axes[0, 2].plot([], [], colors_1[i], 
                                                              label=f'国家1-行业{i+1}', linewidth=2)
            self.lines[f'p{i+1}_2'], = self.axes[0, 2].plot([], [], colors_2[i], 
                                                              label=f'国家2-行业{i+1}', linewidth=2)
        self.axes[0, 2].set_title('各行业价格', fontsize=12)
        self.axes[0, 2].legend(fontsize=8, ncol=2, loc='upper right')
        self.axes[0, 2].grid(True, alpha=0.3)
        
        # 效用线条
        self.lines['utility_1'], = self.axes[0, 3].plot([], [], 'b-', label='国家1', linewidth=2)
        self.lines['utility_2'], = self.axes[0, 3].plot([], [], 'r-', label='国家2', linewidth=2)
        self.axes[0, 3].set_title('效用水平', fontsize=12)
        self.axes[0, 3].legend(fontsize=10)
        self.axes[0, 3].grid(True, alpha=0.3)
        
        # 出口线条
        self.lines['export_1'], = self.axes[1, 0].plot([], [], 'b-', label='国家1', linewidth=2)
        self.lines['export_2'], = self.axes[1, 0].plot([], [], 'r-', label='国家2', linewidth=2)
        self.axes[1, 0].set_title('总出口量', fontsize=12)
        self.axes[1, 0].legend(fontsize=10)
        self.axes[1, 0].grid(True, alpha=0.3)
        
        # 国外竞品消费
        self.lines['co_1'], = self.axes[1, 1].plot([], [], 'b-', label='国家1', linewidth=2)
        self.lines['co_2'], = self.axes[1, 1].plot([], [], 'r-', label='国家2', linewidth=2)
        self.axes[1, 1].set_title('国外竞品消费(平均)', fontsize=12)
        self.axes[1, 1].legend(fontsize=10)
        self.axes[1, 1].grid(True, alpha=0.3)
        
        # 中间品使用
        self.lines['intermediate_1'], = self.axes[1, 2].plot([], [], 'b-', label='国家1', linewidth=2)
        self.lines['intermediate_2'], = self.axes[1, 2].plot([], [], 'r-', label='国家2', linewidth=2)
        self.axes[1, 2].set_title('中间品平均使用量', fontsize=12)
        self.axes[1, 2].legend(fontsize=10)
        self.axes[1, 2].grid(True, alpha=0.3)
        
        # 成本线条
        self.lines['cost_1'], = self.axes[1, 3].plot([], [], 'b-', label='国家1', linewidth=2)
        self.lines['cost_2'], = self.axes[1, 3].plot([], [], 'r-', label='国家2', linewidth=2)
        self.axes[1, 3].set_title('总成本', fontsize=12)
        self.axes[1, 3].legend(fontsize=10)
        self.axes[1, 3].grid(True, alpha=0.3)
        
        # 创建动画
        self.anim = FuncAnimation(self.fig, self.animate_frame, frames=self.total_periods, 
                                 interval=200, repeat=False, blit=False)
        
        # 保存动画（适用于WSL环境）
        try:
            print("正在保存动画到 simulation_animation.mp4...")
            self.anim.save('simulation_animation.mp4', writer='ffmpeg', fps=5, bitrate=1800)
            print("动画已成功保存到 simulation_animation.mp4")
        except Exception as e:
            print(f"动画保存失败: {e}")
            print("请确保已安装 ffmpeg: sudo apt install ffmpeg")
        
        # 在WSL环境下，plt.show()可能无法正常显示
        # 建议使用保存的动画文件进行查看
        try:
            plt.show()
        except Exception as e:
            print(f"图形界面显示可能不可用（WSL环境常见）: {e}")
            print("请查看保存的动画文件: simulation_animation.mp4")
        
        # 模拟完成后的操作
        self.print_final_data()
        self.save_to_csv()
        print(f"\n数据已保存到CSV文件，便于在WSL环境下使用")
        
        return self
    
    def animate_frame(self, frame):
        """动画帧更新函数，负责每一帧的数据更新和图形绘制。
        
        每一帧执行：
        1. 检查是否到达冲击时点，如是则施加冲击
        2. 执行一步模型迭代
        3. 更新所有图表的数据
        4. 调整坐标轴范围以适应新数据
        5. 添加冲击时点标记线
        
        这个函数是动态可视化的核心，实时展示经济系统的演化过程。
        
        Args:
            frame (int): 当前帧数（对应模拟时期）
            
        Returns:
            list: 更新的图形对象列表
        """
        # 在指定期间施加冲击前，保存冲击前状态
        if frame == self.shock_period:
            self.save_pre_shock_state()
            self.apply_shocks(self.tariff_rate, self.new_export_quotas)
        
        # 执行一步模拟
        self.step()
        
        # 获取当前数据
        periods = list(range(len(self.history['I'][0])))
        
        if len(periods) > 0:
            # 更新GDP
            self.lines['gdp_1'].set_data(periods, self.history['I'][0])
            self.lines['gdp_2'].set_data(periods, self.history['I'][1])
            
            # 更新产出（所有4个行业）
            for i in range(4):
                y_1 = [y[i] for y in self.history['Y'][0]]
                y_2 = [y[i] for y in self.history['Y'][1]]
                self.lines[f'y{i+1}_1'].set_data(periods, y_1)
                self.lines[f'y{i+1}_2'].set_data(periods, y_2)
            
            # 更新价格（所有4个行业）
            for i in range(4):
                p_1 = [p[i] for p in self.history['p'][0]]
                p_2 = [p[i] for p in self.history['p'][1]]
                self.lines[f'p{i+1}_1'].set_data(periods, p_1)
                self.lines[f'p{i+1}_2'].set_data(periods, p_2)
            
            # 更新效用
            self.lines['utility_1'].set_data(periods, self.history['Utility'][0])
            self.lines['utility_2'].set_data(periods, self.history['Utility'][1])
            
            # 更新出口（总量）
            export_1 = [np.sum(e) for e in self.history['Export'][0]]
            export_2 = [np.sum(e) for e in self.history['Export'][1]]
            self.lines['export_1'].set_data(periods, export_1)
            self.lines['export_2'].set_data(periods, export_2)
            
            # 更新国外竞品消费
            co_1 = [np.mean(co) for co in self.history['C_O'][0]]
            co_2 = [np.mean(co) for co in self.history['C_O'][1]]
            self.lines['co_1'].set_data(periods, co_1)
            self.lines['co_2'].set_data(periods, co_2)
            
            # 更新中间品使用
            self.lines['intermediate_1'].set_data(periods, self.history['X'][0])
            self.lines['intermediate_2'].set_data(periods, self.history['X'][1])
            
            # 更新成本
            self.lines['cost_1'].set_data(periods, self.history['Cost'][0])
            self.lines['cost_2'].set_data(periods, self.history['Cost'][1])
            
            # 添加冲击时点线
            if frame >= self.shock_period:
                for ax in self.axes.flat:
                    if not hasattr(ax, '_shock_line_added'):
                        ax.axvline(x=self.shock_period, color='red', linestyle=':', alpha=0.7, linewidth=2)
                        ax._shock_line_added = True
            
            # 动态调整坐标轴
            for ax in self.axes.flat:
                if len(periods) > 1:
                    ax.set_xlim(0, max(periods) + 2)
                    # 获取所有线条的y数据来设置y轴范围
                    all_y_data = []
                    for line in ax.lines:
                        if line.get_linestyle() != ':':  # 排除冲击线
                            y_data = line.get_ydata()
                            if len(y_data) > 0 and not np.any(np.isnan(y_data)) and not np.any(np.isinf(y_data)):
                                all_y_data.extend(y_data)
                    
                    if all_y_data:
                        y_min, y_max = min(all_y_data), max(all_y_data)
                        y_range = y_max - y_min
                        if y_range > 0:
                            ax.set_ylim(y_min - 0.05*y_range, y_max + 0.05*y_range)
        
        # 更新图形标题显示当前期数
        self.fig.suptitle(f'两国供应链对抗模拟 - 第{frame+1}期 (冲击期: 第{self.shock_period+1}期)', 
                         fontsize=16, fontweight='bold', y=0.95)
        
        return list(self.lines.values())

def main():
    """主函数，用于从命令行接收用户输入的冲击参数并启动模拟。
    
    交互式界面允许用户：
    1. 设定关税税率冲击强度
    2. 为每个国家的每个行业设定新的出口配额
    3. 启动模拟并观察结果
    
    这提供了一个用户友好的政策实验平台。
    
    Returns:
        SupplyChainSimulation: 完成模拟的实例对象
    """
    print("=== 两国供应链对抗模拟 ===")
    print("请输入冲击参数：")
    
    tariff_rate = float(input("关税税率 (例如0.1表示10%): "))
    
    quota_1 = []
    quota_2 = []
    
    # 动态获取行业数量
    num_industries = Nl[0]  # 假设两国行业数量相同
    
    print(f"\n请输入各行业的新出口配额：")
    for i in range(num_industries):
        q1 = float(input(f"国家1-行业{i+1}出口配额: "))
        quota_1.append(q1)
    for i in range(num_industries):
        q2 = float(input(f"国家2-行业{i+1}出口配额: "))
        quota_2.append(q2)
    
    new_export_quotas = [quota_1, quota_2]
    
    print(f"\n开始模拟...")
    print(f"关税率: {tariff_rate*100:.1f}%")
    print(f"国家1新配额: {quota_1}")
    print(f"国家2新配额: {quota_2}")
    
    simulator = SupplyChainSimulation()
    return simulator.run_simulation(tariff_rate, new_export_quotas, shock_period=20, total_periods=50)

if __name__ == "__main__":
    main()