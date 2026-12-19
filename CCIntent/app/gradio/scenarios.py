"""Scenario cards for collecting new test messages.

Cards are written in English on purpose: if writers saw Bangla wording, they would
copy it, and the test would no longer measure whether the models handle new phrasing.
"""

LABELS = ["mobile_money", "bank_service", "telecom_sim_pack",
          "security_otp", "complaint_helpline", "generic_dialogue"]

LABEL_GUIDE = {
    "mobile_money": "Mobile wallet (bKash, Nagad, Rocket, Upay): send money, cash in/out, agent, wallet balance, bill or merchant payment, money sent to a wrong number.",
    "bank_service": "Bank account or card: balance, statement, debit/credit card, ATM, loan or DPS instalment, cheque book, branch, FDR, remittance.",
    "telecom_sim_pack": "Mobile operator (GP, Robi, Banglalink, Teletalk): recharge, internet/minute packs, SIM replacement, network signal, call drop, subscriptions, auto-renew.",
    "security_otp": "Security: OTP or verification code, PIN or password, account locked for security, suspicious login, fraud or scam calls asking for codes.",
    "complaint_helpline": "Complaints and contact: filing or following up a complaint, complaint/ticket number, helpline number, talking to customer care, callback.",
    "generic_dialogue": "Conversation with no specific service: greetings, thanks, apologies, 'please wait', asking to repeat, language preference, general app troubleshooting.",
}

# (id, label, situation). The writer chooses whether to write as the customer or as the agent.
SCENARIOS = [
    ("MM1", "mobile_money", "You sent money from your wallet to a wrong number and want it back."),
    ("MM2", "mobile_money", "You cashed out at an agent shop, but the agent says the money never arrived."),
    ("MM3", "mobile_money", "Money you sent to your mother's wallet has not reached her after an hour."),
    ("MM4", "mobile_money", "You want to know the daily or monthly send-money limit of your wallet."),
    ("MM5", "mobile_money", "You paid an electricity bill from your wallet; money was deducted but the bill shows unpaid."),
    ("MM6", "mobile_money", "You want to open a new mobile wallet account and ask what is needed."),
    ("BS1", "bank_service", "You want to check the balance of your bank savings account."),
    ("BS2", "bank_service", "Your debit card is lost and you need a replacement."),
    ("BS3", "bank_service", "The ATM did not give you cash, but your account was debited."),
    ("BS4", "bank_service", "You want to know when your next loan or DPS instalment will be deducted."),
    ("BS5", "bank_service", "You need a new cheque book or a bank statement."),
    ("BS6", "bank_service", "You ask whether a remittance from abroad has reached your bank account."),
    ("TS1", "telecom_sim_pack", "You recharged your phone but the balance did not increase."),
    ("TS2", "telecom_sim_pack", "You bought an internet pack but mobile data is not working."),
    ("TS3", "telecom_sim_pack", "Your SIM card is lost and you want a new one with the same number."),
    ("TS4", "telecom_sim_pack", "The network signal at your home is very weak or calls keep dropping."),
    ("TS5", "telecom_sim_pack", "A subscription you never wanted is charging you every day."),
    ("TS6", "telecom_sim_pack", "You want to turn off auto-renewal of a pack or find a cheaper pack."),
    ("SO1", "security_otp", "You are trying to log in but the OTP never arrives."),
    ("SO2", "security_otp", "You received an OTP you never requested and you are worried."),
    ("SO3", "security_otp", "Your account is locked after entering a wrong PIN several times."),
    ("SO4", "security_otp", "You forgot your password or PIN and want to reset it."),
    ("SO5", "security_otp", "Someone called claiming to be from the company and asked for your code."),
    ("SO6", "security_otp", "You got an alert about a login from a device you do not recognise."),
    ("CH1", "complaint_helpline", "You want to file a formal complaint about the service."),
    ("CH2", "complaint_helpline", "You filed a complaint last week and still have no answer."),
    ("CH3", "complaint_helpline", "You want to speak to a human at customer care, not a bot."),
    ("CH4", "complaint_helpline", "You lost your complaint or ticket number."),
    ("CH5", "complaint_helpline", "You want to complain about rude behaviour by staff or an agent."),
    ("CH6", "complaint_helpline", "You ask for a callback because the helpline never answers."),
    ("GD1", "generic_dialogue", "You greet the support agent at the start of a chat."),
    ("GD2", "generic_dialogue", "You thank the agent at the end of a conversation."),
    ("GD3", "generic_dialogue", "You did not understand the last message and ask them to repeat."),
    ("GD4", "generic_dialogue", "You ask whether the agent can talk in Bangla."),
    ("GD5", "generic_dialogue", "You ask the other person to wait a moment while you check something."),
    ("GD6", "generic_dialogue", "You say everything is clear and you have no more questions."),
]
