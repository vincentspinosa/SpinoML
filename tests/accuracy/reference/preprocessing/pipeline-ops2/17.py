w = df['when'].dt
out({'year': w.year, 'quarter': w.quarter, 'month': w.month, 'day': w.day, 'dayofweek': w.dayofweek, 'dayofyear': w.dayofyear, 'weekofyear': w.isocalendar().week.astype(float), 'hour': w.hour, 'minute': w.minute, 'second': w.second, 'is_month_end': w.is_month_end.astype(float)})
