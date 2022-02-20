## 二分类器进行多分类

### OvA、OvO策略
利用二元分类器解决多分类问题可以分为两种策略： - one-versus-all(OvA)策略，也可以称one-versus-rest(OvR)，简称一对多。 - one-versus-one(OvO)策略，简称一对一，应该有人用OvO当过文字表情吧。

1、one-vs-rest 假设多分类的类别是K个，那么一共需要训练K个二分类器，其中每个二分类器将第k类样本作为正例，其余都作为负例。

2、one-vs-one 假设多分类的类别为K个，那么一共需要训练K(K-1)/2个二分类器。新的样本到来时，遍历一遍所有二分类器，最终得到的结果频次最多的类就是最终该样本的分类结果（即投票，集成的思想）。


二元分问题会是我们生活中比较常见的一类问题，比如邮件可以分为垃圾邮件和非垃圾邮件、一个人患病或者不患病，但除此之外也会遇到一些多元分类问题，比如天气可以分为晴、阴、雨、雪等等。

通过算法构建的分类器就以分为二元分类器和多元分类器，前者可以区分两个类别标签，后者则可以区分两个以上的类别标签。对于算法而言，像SVM、逻辑回归等是严格的二元分类算法，而像朴素贝叶斯、随机森林这类算法则可以直接处理多元分类问题。但利用二元分类器处理多分类问题是可行的，下面将以逻辑回归结合鸢尾花数据集为例介绍。


用过鸢尾花数据集的伙伴应该知道这份数据集的类别标签共有三类，分别是山鸢尾（setosa）、变色鸢尾（versicolor）和维吉尼亚鸢尾（virginica），因为有三个类别嘛，所以就构造三个二元分类器，假设为山-分类器、变-分类器和维-分类器。训练时将某个类别的样本归为一类，其余类别的样本归为另一类，这样对于某个未知类别的样本，三个分类器都会有一个决策分数(概率)，然后取最高决策分数的一个类别作为该样本的类别，这种方式就属于一对多法。

而一对一的做法是构建多个任意两类样本间的二元分类器，原理类似于组队，比如上述三个标签变量可以组成山和变、山和维、变和维，如果类别为n的话，需要的分类器个数为$\frac{n(n-1)}{2}$。最后也是取决策分数最高的一个类别作为某个未知类别的样本最终分类。

从上面介绍中也很容易可得出两者的优缺点： - OvA缺点：因为是一个类别对多个类别(1:N的关系)，所以在训练时可能会更偏向多类别的一方。 - OvA优点：假设有n个类别，只需要构建n个分类器。 - OvO缺点：在标签类别很多的情况下，需要构建很多个二元分类器，不论构建还是训练的过程都比较麻烦 - OvO优点：每个分类器只需要在包含两个类别的部分数据上训练，无需在整个数据集上。

这两种策略的基本思想都是通过构建多个二元分类器来解决多分类问题。大多数二元分类算法比较适用OvA策略，当然并不是全部，并且还需要根据数据集的特点而定。下面利用逻辑回归在鸢尾花数据集上建模，因为数据集比较简单，我们又是只讲这种方法，所以省略掉了分析之类的操作。

二分类器进行多分类的代码实验如下：

 #coding=utf8

    import pandas as pd
    from sklearn.datasets import load_iris
    from sklearn.multiclass import OneVsOneClassifier,OneVsRestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    feature_names = load_iris().feature_names
    dataset_data = pd.DataFrame(load_iris().data,columns=feature_names)
    dataset_target = pd.DataFrame(load_iris().target,columns=['target'])
    data = pd.concat([dataset_data,dataset_target],axis = 1)

    #获取标签变量的类别
    unique_targets = data['target'].unique()
    print (unique_targets)

    # 采用OvA策略，三个类别对应三个模型，用字典格式存储
    models = {}

    X_train,X_test,y_train,y_test = train_test_split(dataset_data,dataset_target,test_size=0.2)

    lr = LogisticRegression()
    lr.fit(X_train,y_train)
    lr_predict = lr.predict(X_test)
    print(classification_report(y_test,lr_predict))

    OvO = OneVsRestClassifier(make_pipeline(StandardScaler(),LogisticRegression()))
    OvO.fit(X_train,y_train)
    ovo_predict = OvO.predict(X_test)

    print('类别标签有:%s' % OvO.classes_)
    print('分类器个数:%d' % len(OvO.estimators_))
    print(classification_report(y_test,ovo_predict))


## 参考：
[如何用二元分类器解决一个多分类任务](https://zhuanlan.zhihu.com/p/163344654)
