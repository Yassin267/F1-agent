import csv,json
from pathlib import Path
from sklearn.metrics import accuracy_score,confusion_matrix
from backend import LABELS,rule,Neural
DATA={
'driver_points':['How many points did Hamilton earn in 2021?','Leclerc points in 2022','What was Norris’s score in 2023?','Alonso total points between 2010 and 2012','How many points did Vettel score in 2015?'],
'driver_podiums':['How many podiums did Leclerc get in 2022?','Count Alonso’s top three results in 2012','Norris top 3 finishes in 2023','How often did Verstappen reach the podium in 2021?','Podium count for Vettel in 2010'],
'circuit_wins':['Hamilton wins at Silverstone before 2020','How often did Senna win at Monaco before 1994?','Vettel victories at Monza between 2008 and 2018','Alonso wins at Barcelona before 2015','Did Schumacher win at Spa in 2004?'],
'constructor_reliability':['How reliable was Williams between 2014 and 2021?','Ferrari classified finishes in 2022','McLaren finish rate in 2019','Red Bull reliability in 2010','Mercedes classified entries in 2023'],
'head_to_head':['Who finished ahead more often, Norris or Ricciardo at McLaren in 2021?','Hamilton versus Bottas at Mercedes in 2019','Compare Vettel and Webber at Red Bull in 2012','Alonso vs Massa at Ferrari in 2013','Teammate comparison of Leclerc and Sainz at Ferrari in 2022'],
'race_podium':['Who won the 2019 German Grand Prix?','Winner of the 2021 British Grand Prix','Race podium for the 2022 Monaco Grand Prix','Who won the 2023 Italian Grand Prix?','Top three at the 2018 Australian Grand Prix'],
'circuit_location':['Where is Silverstone?','What country hosts Monza?','Which city is the circuit of Monaco in?','Location of Suzuka','Where is the Bahrain circuit located?'],
'pole_positions':['How many poles did Hamilton get in 2020?','Vettel pole positions in 2011','Who qualified first more often: count Alonso in 2006','Leclerc poles in 2022','Norris pole count in 2024'],
'fastest_pit':['Quickest pit stop at the 2023 Qatar Grand Prix','Fastest pitstop at the 2021 British Grand Prix','Minimum pit lane time at the 2019 German Grand Prix','Who had the quickest stop at the 2022 Monaco Grand Prix?','Fastest pit stop at the 2023 Italian Grand Prix'],
'season_leader':['Who had the most points in 2021?','Points leader in 2010','Who topped the points table in 2012?','Highest points in 2023','Who was the points leader in 2016?'],
'prediction':['Predict Norris at the 2024 Miami Grand Prix','Forecast Leclerc at the 2024 Monaco Grand Prix','Will Hamilton reach the podium at the 2024 British Grand Prix?','Podium probability for Alonso at the 2023 Bahrain Grand Prix','Chance of a podium for Verstappen at the 2024 Dutch Grand Prix'],
'out_of_scope':['What is Hamilton’s salary?','What is the weather tomorrow?','Give me a pasta recipe','What is the ticket price for Monaco?','Who won the football match?']}
def main():
    pairs=[(q,k) for k,qs in DATA.items() for q in qs]; neural=Neural(); labels=LABELS+['clarify']; out={}
    for name,fn in [('rule',rule),('embedding',neural.classify)]:
        gold=[k for q,k in pairs]; pred=[fn(q) or 'clarify' for q,k in pairs]; out[name]={'accuracy':accuracy_score(gold,pred),'labels':labels,'confusion_matrix':confusion_matrix(gold,pred,labels=labels).tolist(),'items':[{'question':q,'gold':k,'predicted':p} for (q,k),p in zip(pairs,pred)]}
    Path('intent_results.json').write_text(json.dumps(out,indent=2)); print({k:v['accuracy'] for k,v in out.items()})
if __name__=='__main__': main()
