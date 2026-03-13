import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn.metrics import r2_score,mean_squared_error
import numpy as np
def visualize(XTrain,Ytrain,dfcolumns):
    print(f"Relationship between {dfcolumns[0]} and {dfcolumns[-1]}")
    sns.lineplot(x=XTrain[dfcolumns[0]],y=Ytrain)
    plt.title("Feature Study hours vs label Marks")
    plt.grid(True)
    plt.show()

    print(f"Relationship between {dfcolumns[1]} and {dfcolumns[-1]}")
    sns.lineplot(x=XTrain[dfcolumns[1]],y=Ytrain)
    plt.title("Feature Sleep hours vs label Marks")
    plt.grid(True)
    plt.show()

#Eqn of regression
#ymean=m1(x1mean)+m2(x2mean)+c

#After getting m1,m2 and C, the model will predict the new values of Y, the eqn will be 
#Ypred=m1x1+m2x2+c -> here model will have m1,m2,,x1,x2 and c already, Y is the new predicted Y for x1 and x2
def TrainModel(df,visualization=False):
    print(df)
    dfcolumns=list(df.columns)
    XTrain=df.drop(dfcolumns[-1],axis=1)
    YTrain=df[dfcolumns[-1]]

    model=linear_model.LinearRegression()
    model.fit(XTrain,YTrain)
    Ypred=model.predict(XTrain)
    print("Predicted values of Y are:\n ",Ypred)
    print("Coefficient of regression is: ",model.coef_)
    print("Y-intercept of the regression line is: ",model.intercept_)

    rsquare=r2_score(YTrain,Ypred)
    print("R2 score of the model is ",rsquare)
    mse=mean_squared_error(YTrain,Ypred)
    print(f"Mean squared error of model is {mse} so RMSE is {np.sqrt(mse)}")
    



    
    if visualization==True:
        visualize(XTrain,YTrain,dfcolumns)



def main():
    df=pd.DataFrame({"Study Hours":[1,2,3,4,5],
                     "Sleep Hours": [7,6,7,6,8],
                     "Marks": [50,55,60,65,70]
    })
    TrainModel(df,visualization=False)




if __name__=="__main__":
    main()